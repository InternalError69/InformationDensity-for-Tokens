"""Exploratory checks (plan: results/exploratory_plan.md).

Check A: cost of a larger vocabulary at three training sizes -> results/explore_datasize.csv
Check B: excess surprisal by token rarity                    -> results/explore_rarity.csv
Summary                                                      -> results/explore.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import OUT, RAW, boot_weights  # noqa: E402
from langs import PARALLELM_ALGOS, PARALLELM_LANGS  # noqa: E402

SIZES = ["parallel10", "parallel3-100", "parallel3"]
EDGES = [0, 8192, 32768, 49152, 65536, 81920]
GROUPS = ["<8k", "8k-33k", "33k-49k", "49k-66k", "66k-82k"]


def path(L, a, v, corpus, kind):
    return RAW / f"parallelm__gpt2_small_{L}_{a}_{v}_{corpus}_42.{kind}.parquet"


def spans(L, a, drop):
    """Excess bits (81920 minus 8192) on byte spans whose ends are token boundaries in both models."""
    t = {v: pd.read_parquet(path(L, a, v, "parallel10", "tokens")) for v in (8192, 81920)}
    tot = {v: x.groupby("sent_id").n_bytes.sum().reindex(range(1012), fill_value=-v) for v, x in t.items()}
    bad = set(tot[8192].index[tot[8192] != tot[81920]]) | set(drop)
    key = {}
    for v in t:
        t[v] = t[v][~t[v].sent_id.isin(bad)]
        key[v] = (t[v].sent_id * 1_000_000 + t[v].groupby("sent_id").n_bytes.cumsum()).to_numpy()
    common = np.intersect1d(key[8192], key[81920])
    ix = {v: np.searchsorted(common, key[v]) for v in t}
    n = len(common)
    bits = {v: np.bincount(ix[v], t[v].surprisal_bits, n) for v in t}
    top = np.zeros(n, int)
    np.maximum.at(top, ix[81920], t[81920].token_id.to_numpy())
    nby = np.bincount(ix[81920], t[81920].n_bytes, n)
    assert np.isclose(bits[8192].sum(), t[8192].surprisal_bits.sum())
    g = np.digitize(top, EDGES[1:-1])
    return pd.DataFrame({"group": g, "excess": bits[81920] - bits[8192], "bytes": nby}), 1012 - len(bad)


def check_b(drop):
    rows = []
    for L in PARALLELM_LANGS:
        for a in PARALLELM_ALGOS:
            d, ns = spans(L, a, drop)
            x = d.groupby("group").agg(n=("excess", "size"), mean_excess=("excess", "mean"),
                                       total=("excess", "sum"), bytes=("bytes", "sum")).reindex(range(5))
            for i, r in x.iterrows():
                rows.append({"lang": L, "algo": a, "group": GROUPS[i], "n_spans": r.n, "mean_excess": r.mean_excess,
                             "excess_bits_per_sentence": r.total / ns, "byte_share": r.bytes / d.bytes.sum()})
    df = pd.DataFrame(rows)
    rho, top = {}, {}
    for (L, a), g in df.groupby(["lang", "algo"], sort=False):
        rho[L, a] = stats.spearmanr(range(5), g.mean_excess).statistic
        top[L, a] = g.mean_excess.iloc[-1]
    rho, top = pd.Series(rho), pd.Series(top)
    return df, {"B1_cells_rho_gt_0": int((rho > 0).sum()), "B2_cells_rarest_positive": int((top > 0).sum()),
                "n": len(rho), "threshold": 20,
                "by_algo": {a: {"rho_gt_0": int((rho.xs(a, level=1) > 0).sum()),
                                "rarest_positive": int((top.xs(a, level=1) > 0).sum())} for a in PARALLELM_ALGOS}}


def check_a():
    cells = [(L, a) for L in ("EN", "AR", "ZH") for a in PARALLELM_ALGOS]
    s = {(L, a, v, c): pd.read_parquet(path(L, a, v, c, "sents"))
         for L, a in cells for v in (32768, 65536) for c in SIZES}
    drop = set().union(*(set(x.sent_id[~x.scored]) for x in s.values()))
    W = boot_weights(1012 - len(drop))
    q = {k: x.total_bits[~x.sent_id.isin(drop)].to_numpy() for k, x in s.items()}
    rows, bs = [], {}
    for L, a in cells:
        for c in SIZES:
            lo, hi = q[L, a, 32768, c], q[L, a, 65536, c]
            b = bs[L, a, c] = 100 * ((W @ hi) / (W @ lo) - 1)
            rows.append({"lang": L, "algo": a, "corpus": c, "bits_32768": lo.mean(), "bits_65536": hi.mean(),
                         "cost_pct": 100 * (hi.mean() / lo.mean() - 1), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    df = pd.DataFrame(rows)
    p = df.pivot(index=["lang", "algo"], columns="corpus", values="cost_pct")[SIZES]
    k = int((p["parallel3"] < p["parallel3-100"]).sum())
    sig = sum(np.percentile(bs[L, a, "parallel3"] - bs[L, a, "parallel3-100"], 97.5) < 0 for L, a in cells)
    return df, {"A1_cells_lower": k, "n": 9, "threshold": 8, "p_sign": float(stats.binomtest(k, 9, .5, alternative="greater").pvalue),
                "A1_cells_lower_ci_excludes_0": int(sig),
                "A2_cells_ordered": int(((p[SIZES[0]] > p[SIZES[1]]) & (p[SIZES[1]] > p[SIZES[2]])).sum()),
                "median_cost_pct": p.median().to_dict(), "excluded_sentences": sorted(int(i) for i in drop)}


if __name__ == "__main__":
    res = {}
    b, res["B"] = check_b([161, 340, 548])
    b.to_csv(OUT / "explore_rarity.csv", index=False, float_format="%.6g")
    need = [path(L, a, v, c, "sents") for L in ("EN", "AR", "ZH") for a in PARALLELM_ALGOS for v in (32768, 65536) for c in SIZES]
    if all(f.exists() for f in need):
        a, res["A"] = check_a()
        a.to_csv(OUT / "explore_datasize.csv", index=False, float_format="%.6g")
    (OUT / "explore.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
