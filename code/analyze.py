"""Metrics and pre-registered tests (see preregistration.md for definitions).

Input : results/raw/*.parquet (from run.py)
Output: results/exp1_goldfish.csv, results/exp3_parallelm.csv, results/exp3_cells.csv,
        results/exp3_steps.csv, results/exp2_word_level.csv, results/tests.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from langs import PARALLELM_ALGOS, PARALLELM_LANGS, PARALLELM_VOCABS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "results/raw", ROOT / "results"
B = 1000
# No regular spaces between words, so "word" is undefined (token level only).
NO_SPACES = {"zho_Hans", "zho_Hant", "jpn_Jpan", "tha_Thai", "khm_Khmr", "lao_Laoo", "mya_Mymr",
             "bod_Tibt"}


# ---------- metrics ----------
def sentence_table(toks: pd.DataFrame, sents: pd.DataFrame, V: int) -> pd.DataFrame:
    """Per-sentence sufficient statistics; every metric is built from these."""
    s = toks.surprisal_bits.to_numpy()
    g = toks.sent_id.to_numpy()
    d = pd.DataFrame({"g": g, "s": s, "s2": s * s, "lt1": s < 1.0,
                      "gtV": s > np.log2(V), "gt10": s > 10.0})
    same = np.r_[False, g[1:] == g[:-1]]
    d["d2"] = np.where(same, np.r_[0.0, np.diff(s)] ** 2, 0.0)
    a = d.groupby("g").agg(n=("s", "size"), S=("s", "sum"), S2=("s2", "sum"), d2=("d2", "sum"),
                           lt1=("lt1", "sum"), gtV=("gtV", "sum"), gt10=("gt10", "sum"))
    a["bytes"] = sents.set_index("sent_id").n_bytes.loc[a.index]
    a["u1"] = a.S2 / a.n - (a.S / a.n) ** 2
    a["u3"] = np.where(a.n >= 2, a.d2 / (a.n - 1).clip(lower=1), np.nan)
    return a


def pooled(a: pd.DataFrame, W: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for each row of W (resample weights, shape R x n_sentences)."""
    f = lambda c: W @ a[c].to_numpy(float)
    n, S, S2, by, ns = f("n"), f("S"), f("S2"), f("bytes"), W.sum(1)
    d1, u2 = S / n, S2 / n - (S / n) ** 2
    ok = a.u3.notna().to_numpy(float)
    return {"D1_bits_per_token": d1, "D2_bytes_per_token": by / n, "D3_bits_per_byte": S / by,
            "U1_within_var": f("u1") / ns, "U2_global_var": u2,
            "U3_local_var": (W @ a.u3.fillna(0).to_numpy()) / (W @ ok),
            "U4_cv": np.sqrt(u2) / d1,
            "T2_share_gt_log2V": f("gtV") / n, "T2_share_gt_10bits": f("gt10") / n,
            "R1_share_lt_1bit": f("lt1") / n, "Q1_bits_per_sentence": S / ns,
            "tokens_per_sentence": n / ns}


def pct(s_sorted, sent_pos, W, q):
    """Weighted percentiles of token surprisal under sentence resampling."""
    out = np.empty((len(W), len(q)))
    for r, w in enumerate(W):
        c = np.cumsum(w[sent_pos])
        out[r] = s_sorted[np.searchsorted(c, np.array(q) * c[-1])]
    return out


def metrics(toks, sents, V, boot_W=None) -> dict:
    a = sentence_table(toks, sents, V)
    one = np.ones((1, len(a)))
    rec = {k: v[0] for k, v in pooled(a, one).items()}
    o = np.argsort(toks.surprisal_bits.to_numpy())
    ss = toks.surprisal_bits.to_numpy()[o]
    sp = np.searchsorted(a.index.to_numpy(), toks.sent_id.to_numpy()[o])
    rec["T1_p95"], rec["T1_p99"] = pct(ss, sp, one, [.95, .99])[0]
    if boot_W is not None:
        b = pooled(a, boot_W)
        p = pct(ss, sp, boot_W, [.95, .99])
        b["T1_p95"], b["T1_p99"] = p[:, 0], p[:, 1]
        for k, v in b.items():
            rec[k + "_lo"], rec[k + "_hi"] = np.percentile(v, [2.5, 97.5])
    return rec


def boot_weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)


def read(name: str):
    return (pd.read_parquet(RAW / f"{name}.tokens.parquet"),
            pd.read_parquet(RAW / f"{name}.sents.parquet"),
            json.loads((RAW / f"{name}.meta.json").read_text()))


# ---------- small statistics helpers ----------
def ols(y, X, groups=None):
    """OLS with intercept already in X. Returns coef, classical se and p, cluster-robust se."""
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    se = np.sqrt(np.diag(XtXi) * (e @ e) / (n - k))
    out = {"b": b, "se": se, "p": 2 * stats.t.sf(np.abs(b / se), n - k),
           "r2": 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))}
    if groups is not None:
        G = np.unique(groups)
        M = sum(np.outer(u, u) for u in (X[groups == g].T @ e[groups == g] for g in G))
        c = len(G) / (len(G) - 1) * (n - 1) / (n - k)
        out["se_cl"] = np.sqrt(np.diag(XtXi @ M @ XtXi) * c)
        out["p_cl"] = 2 * stats.t.sf(np.abs(b / out["se_cl"]), len(G) - 1)
    return out


def boot_langs(df, fn):
    rng = np.random.default_rng(0)
    v = [fn(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(B)]
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def slope(d, cv="U4_cv", d1="D1_bits_per_token"):
    return np.polyfit(np.log(d[d1]), np.log(d[cv]), 1)[0]


def rho(d, x, y):
    return stats.spearmanr(d[x], d[y]).statistic


def est(df, fn):
    return {"est": float(fn(df)), "ci95": boot_langs(df, fn), "n": len(df)}


# ---------- experiments ----------
def exp1():
    rows, words = [], []
    W = boot_weights(1012)
    for p in sorted(RAW.glob("goldfish-models__*.meta.json")):
        toks, sents, m = read(p.name.removesuffix(".meta.json"))
        assert sents.scored.all()
        base = {"model": m["model_id"], "flores": m["flores"], "vocab": m["vocab_size"]}
        rows.append(base | metrics(toks, sents, m["vocab_size"], W))
        if m["flores"] not in NO_SPACES:
            w = (toks[toks.word_idx >= 0].groupby(["sent_id", "word_idx"], as_index=False)
                 .surprisal_bits.sum())
            s = w.surprisal_bits
            words.append(base | {"bits_per_word": s.mean(), "cv_word": s.std(ddof=0) / s.mean()})
    df = pd.DataFrame(rows)
    eng = df.loc[df.flores == "eng_Latn", "tokens_per_sentence"].item()
    df.insert(3, "token_premium", df.tokens_per_sentence / eng)
    return df, pd.DataFrame(words)


def exp2(df, words):
    latin = df[df.flores.str.endswith("_Latn")]
    prem = df[df.flores != "eng_Latn"]
    sw = lambda d: slope(d, "cv_word", "bits_per_word")
    return {"P2a_rho_U2_D1": est(df, lambda d: rho(d, "U2_global_var", "D1_bits_per_token")),
            "P2b_slope": est(df, slope),
            "P2c_rho_CV_premium": est(df, lambda d: rho(d, "U4_cv", "token_premium")),
            "P2c_without_english": est(prem, lambda d: rho(d, "U4_cv", "token_premium")),
            "robust_latin_slope": est(latin, slope),
            "robust_latin_rho_U2_D1": est(latin, lambda d: rho(d, "U2_global_var", "D1_bits_per_token")),
            "robust_word_slope": est(words, sw)}


def exp3(skip_first_word=False):
    """skip_first_word (exploratory): byte-level BPE sees sentence starts without a leading space,
    a rare form in training, and pays ~15 extra bits there. Dropping word 0 removes this.
    ZH is left out of that variant because its sentences have no space-delimited words."""
    names = {(L, a, v): f"parallelm__gpt2_small_{L}_{a}_{v}_parallel10_42"
             for L in PARALLELM_LANGS for a in PARALLELM_ALGOS for v in PARALLELM_VOCABS
             if not (skip_first_word and L == "ZH")}
    drop = set()
    for n in names.values():
        s = pd.read_parquet(RAW / f"{n}.sents.parquet")
        drop |= set(s.sent_id[~s.scored])
    W = boot_weights(1012 - len(drop))
    rows = []
    for (L, a, v), n in names.items():
        toks, sents, m = read(n)
        toks, sents = toks[~toks.sent_id.isin(drop)], sents[~sents.sent_id.isin(drop)]
        if skip_first_word:
            toks = toks[toks.word_idx != 0]
            rows.append({"lang": L, "algo": a, "vocab": v} | metrics(toks, sents, v))
            continue
        rows.append({"lang": L, "algo": a, "vocab": v} | metrics(toks, sents, v, W))
    return pd.DataFrame(rows), sorted(int(x) for x in drop)


def exp3_tests(df):
    cells, steps = [], []
    for (L, a), g in df.groupby(["lang", "algo"], sort=False):
        g = g.sort_values("vocab")
        d1, cv, q = (g[c].to_numpy() for c in ("D1_bits_per_token", "U4_cv", "Q1_bits_per_sentence"))
        cells.append({"lang": L, "algo": a, "d1_monotone": bool((np.diff(d1) > 0).all()),
                      "argmin_Q1_vocab": int(g.vocab.iloc[q.argmin()]),
                      "rho_cv_vocab": stats.spearmanr(g.vocab, cv).statistic,
                      "slope_logCV_logD1": np.polyfit(np.log(d1), np.log(cv), 1)[0],
                      "Q1_pct_8k_to_82k": 100 * (q[-1] / q[0] - 1)})
        for i in range(4):
            steps.append({"lang": L, "algo": a, "v0": int(g.vocab.iloc[i]), "v1": int(g.vocab.iloc[i + 1]),
                          "dQ1": q[i + 1] - q[i], "dD1": d1[i + 1] - d1[i], "dCV": cv[i + 1] - cv[i],
                          "dlogQ1": np.log(q[i + 1] / q[i])})
    cells, steps = pd.DataFrame(cells), pd.DataFrame(steps)
    nc = len(cells)

    def binom(k, n, p0, thr):
        return {"k": int(k), "n": int(n), "chance": p0, "threshold": thr, "threshold_met": bool(k >= thr),
                "p": float(stats.binomtest(int(k), int(n), p0, alternative="greater").pvalue)}

    t = {"P3a": binom(cells.d1_monotone.sum(), nc, 1 / 120, round(.9 * nc)),
         "P3b": binom((cells.argmin_Q1_vocab <= 49152).sum(), nc, 3 / 5, round(23 / 30 * nc)),
         "P3c": binom((cells.rho_cv_vocab < 0).sum(), nc, 1 / 2, round(2 / 3 * nc))}
    fe = pd.get_dummies(steps.lang).to_numpy(float)

    def reg(yc, extra=None, sub=None):
        m = np.ones(len(steps), bool) if sub is None else sub
        X = np.c_[steps.dD1, steps.dCV, fe] if extra is None else np.c_[steps.dD1, steps.dCV, fe, extra]
        X = X[m]
        X = X[:, np.abs(X).sum(0) > 0]
        r = ols(steps[yc].to_numpy()[m], X, steps.lang.to_numpy()[m])
        return {"coef_dD1": r["b"][0], "p_dD1": r["p"][0], "coef_dCV": r["b"][1], "se_dCV": r["se"][1],
                "p_dCV": r["p"][1], "p_dCV_cluster_lang": r["p_cl"][1], "r2": r["r2"], "n": int(m.sum())}

    main = reg("dQ1")
    t["P3d"] = main | {"p": main["p_dCV"], "threshold_met": bool(main["coef_dCV"] > 0 and main["p_dCV"] < .05)}
    piv = df.pivot_table(index=["lang", "vocab"], columns="algo", values=["D1_bits_per_token", "U4_cv"])
    d1ok = piv["D1_bits_per_token"]["superbpe"] > piv["D1_bits_per_token"]["bpe"]
    cvok = piv["U4_cv"]["superbpe"] < piv["U4_cv"]["bpe"]
    t["P3e"] = binom((d1ok & cvok).sum(), len(piv), 1 / 2, len(piv) // 2 + 1) | {
        "n_D1_higher": int(d1ok.sum()), "n_CV_lower": int(cvok.sum())}

    ps = sorted((t[k]["p"], k) for k in ("P3a", "P3b", "P3c", "P3d", "P3e"))
    run = 0.0
    for i, (p, k) in enumerate(ps):
        run = max(run, min(1.0, (5 - i) * p))
        t[k]["p_holm"] = run
        t[k]["supported"] = bool(t[k]["threshold_met"] and run < .05)
    size = pd.get_dummies(steps.v0).to_numpy(float)[:, 1:]
    robust = {"P3d_log_quality": reg("dlogQ1"), "P3d_plus_vocab_step_effects": reg("dQ1", size)}
    for a in PARALLELM_ALGOS:
        robust[f"P3d_{a}_only"] = reg("dQ1", sub=(steps.algo == a).to_numpy())
    return cells, steps, t, robust


def q1_paired(drop):
    """Exploratory: paired bootstrap of sentence bits, vocab 81920 minus 8192, per cell."""
    W, out = boot_weights(1012 - len(drop)), []
    for L in PARALLELM_LANGS:
        for a in PARALLELM_ALGOS:
            q = []
            for v in (8192, 81920):
                t = pd.read_parquet(RAW / f"parallelm__gpt2_small_{L}_{a}_{v}_parallel10_42.sents.parquet")
                q.append(t.total_bits[~t.sent_id.isin(drop)].to_numpy())
            d = q[1] - q[0]
            lo, hi = np.percentile(W @ d / len(d), [2.5, 97.5])
            out.append({"lang": L, "algo": a, "dQ1": d.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def main():
    df, words = exp1()
    df.to_csv(OUT / "exp1_goldfish.csv", index=False, float_format="%.6g")
    words.to_csv(OUT / "exp2_word_level.csv", index=False, float_format="%.6g")
    p3, dropped = exp3()
    p3.to_csv(OUT / "exp3_parallelm.csv", index=False, float_format="%.6g")
    cells, steps, t3, robust = exp3_tests(p3)
    cells.to_csv(OUT / "exp3_cells.csv", index=False, float_format="%.6g")
    steps.to_csv(OUT / "exp3_steps.csv", index=False, float_format="%.6g")
    pq = q1_paired(dropped)
    pq.to_csv(OUT / "exp3_q1_paired.csv", index=False, float_format="%.6g")
    p3w, _ = exp3(skip_first_word=True)
    cw, _, tw, rw = exp3_tests(p3w)
    robust["Q1_82k_vs_8k"] = {"worse_ci_above_0": int((pq.lo > 0).sum()),
                              "better_ci_below_0": int((pq.hi < 0).sum()), "n": len(pq)}
    robust["slope_logCV_logD1_by_algo"] = cells.groupby("algo").slope_logCV_logD1.agg(["min", "median", "max"]).to_dict("index")
    robust["skip_first_word"] = tw | {"P3d_by_algo": {k: v for k, v in rw.items() if k.endswith("_only")}}
    res = {"exp2": exp2(df, words), "exp3": t3, "exp3_exploratory": robust,
           "exp3_excluded_sentences": dropped}
    (OUT / "tests.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
