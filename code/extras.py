"""Supporting numbers computed from the raw per-token files -> results/extras.json, results/extras_pieces.csv

1. Surprisal of the first piece of a word vs later pieces (parallel10 models).
2. Lag-1 correlation of surprisal between consecutive pieces inside a word.
3. Cost of the first word of each sentence, by algorithm.
4. Share of <unk> tokens in every scored model (needs tokenizer.json from the Hub).
5. Check A: does D1 rise and CV fall from 32768 to 65536 at each training size?
Languages written without spaces (ZH) are left out of 1-3.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import OUT, RAW  # noqa: E402
from langs import PARALLELM_ALGOS, PARALLELM_LANGS, PARALLELM_VOCABS  # noqa: E402

DROP = {161, 340, 548}
SPACED = [L for L in PARALLELM_LANGS if L != "ZH"]


def tokens(L, a, v, corpus="parallel10"):
    t = pd.read_parquet(RAW / f"parallelm__gpt2_small_{L}_{a}_{v}_{corpus}_42.tokens.parquet")
    return t[~t.sent_id.isin(DROP)]


def pieces(t):
    """Per-token flags: first piece of its word, word has >1 piece, previous token in same word."""
    w = t.sent_id.to_numpy() * 100_000 + t.word_idx.to_numpy()
    first = np.r_[True, w[1:] != w[:-1]]
    size = pd.Series(w).map(pd.Series(w).value_counts()).to_numpy()
    return first, size > 1


def piece_stats(L, a, v):
    t = tokens(L, a, v)
    t = t[t.word_idx > 0]                                   # first word handled separately
    s = t.surprisal_bits.to_numpy()
    first, multi = pieces(t)
    later = ~first
    prev_same = np.r_[False, later[1:]]                     # token i has a predecessor in its word
    x, y = s[:-1][prev_same[1:]], s[1:][prev_same[1:]]
    return {"lang": L, "algo": a, "vocab": v,
            "first_piece_bits_all_words": s[first].mean(),
            "first_piece_bits_multi_words": s[first & multi].mean(),
            "later_piece_bits": s[later].mean(),
            "share_words_multi": (first & multi).sum() / first.sum(),
            "lag1_corr_within_word": np.corrcoef(x, y)[0, 1] if len(x) > 2 else np.nan,
            "first_word_bits": tokens(L, a, v).query("word_idx == 0").groupby("sent_id").surprisal_bits.sum().mean()}


def unk_id(model_id):
    from huggingface_hub import hf_hub_download
    tj = json.load(open(hf_hub_download(model_id, "tokenizer.json")))
    m = tj["model"]
    if m.get("type") == "Unigram":
        return m.get("unk_id")
    tok = m.get("unk_token")
    if tok is None:
        return None
    return m.get("vocab", {}).get(tok)


def unk_shares():
    from huggingface_hub import constants
    rows = []
    for meta in sorted(RAW.glob("*.meta.json")):
        mid = json.load(open(meta))["model_id"]
        uid = unk_id(mid)
        t = pd.read_parquet(str(meta).replace(".meta.json", ".tokens.parquet"), columns=["token_id"])
        rows.append({"model": mid, "unk_id": uid, "unk_share": float((t.token_id == uid).mean()) if uid is not None else 0.0})
    shutil.rmtree(constants.HF_HUB_CACHE, ignore_errors=True)
    return pd.DataFrame(rows)


def d1_cv(L, a, v, corpus):
    s = tokens(L, a, v, corpus).surprisal_bits.to_numpy()
    return s.mean(), s.std() / s.mean()


def check_a_shape():
    out = {}
    for corpus in ("parallel10", "parallel3-100", "parallel3"):
        up = down = 0
        for L in ("EN", "AR", "ZH"):
            for a in PARALLELM_ALGOS:
                (d_lo, c_lo), (d_hi, c_hi) = d1_cv(L, a, 32768, corpus), d1_cv(L, a, 65536, corpus)
                up += d_hi > d_lo
                down += c_hi < c_lo
        out[corpus] = {"D1_rises": int(up), "CV_falls": int(down), "n": 9}
    return out


def main():
    p = pd.DataFrame([piece_stats(L, a, v) for L in SPACED for a in PARALLELM_ALGOS for v in PARALLELM_VOCABS])
    p.to_csv(OUT / "extras_pieces.csv", index=False, float_format="%.6g")
    by = p.groupby(["algo", "vocab"])
    res = {
        "languages": SPACED,
        "excluded_sentences": sorted(DROP),
        "median_over_languages": {
            col: {f"{a}_{v}": round(float(x), 3) for (a, v), x in by[col].median().items()}
            for col in ["first_piece_bits_all_words", "first_piece_bits_multi_words", "later_piece_bits",
                        "lag1_corr_within_word", "first_word_bits"]},
        "lag1_corr_within_word_all_models": {
            "median": float(p.lag1_corr_within_word.median()),
            "share_positive": float((p.lag1_corr_within_word > 0).mean()),
            "min": float(p.lag1_corr_within_word.min()), "max": float(p.lag1_corr_within_word.max())},
        "check_A_shape_32768_to_65536": check_a_shape(),
    }
    f = OUT / "extras_unk.csv"
    if "--redo-unk" in sys.argv or not f.exists():          # the <unk> check downloads every tokenizer
        unk_shares().to_csv(f, index=False, float_format="%.6g")
    u = pd.read_csv(f)
    res["unk_share"] = {"n_models": int(len(u)), "n_with_unk_token": int(u.unk_id.notna().sum()),
                        "max": float(u.unk_share.max()), "model_at_max": u.loc[u.unk_share.idxmax(), "model"],
                        "median": float(u.unk_share.median())}
    json.dump(res, open(OUT / "extras.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
