"""Score FLORES-200 devtest with a list of models; one model at a time, cache deleted after.

Usage:
  python code/run.py --models goldfish-models/eng_latn_1000mb parallelm/gpt2_small_DE_bpe_32768_parallel10_42
  python code/run.py --set parallelm   # all 150 parallel10 models
  python code/run.py --set goldfish    # all Goldfish 1000mb models with a FLORES match
Outputs per model: results/raw/<model>.tokens.parquet, .sents.parquet, .meta.json
Skips models already done (resume-safe).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import load, score  # noqa: E402
from langs import flores_code, goldfish_models, parallelm_models  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FLORES = ROOT / "data/flores200_dataset/devtest"
OUT = ROOT / "results/raw"


def run_one(model_id: str, keep_cache: bool = False) -> None:
    name = model_id.replace("/", "__")
    meta_p = OUT / f"{name}.meta.json"
    if meta_p.exists():
        print(f"skip {model_id}")
        return
    lang = flores_code(model_id)
    S = (FLORES / f"{lang}.devtest").read_text(encoding="utf-8").splitlines()
    t0 = time.time()
    lm = load(model_id)
    t1 = time.time()
    toks, sents = score(lm, S)
    t2 = time.time()
    toks.to_parquet(OUT / f"{name}.tokens.parquet", index=False)
    sents.to_parquet(OUT / f"{name}.sents.parquet", index=False)
    meta = dict(model_id=model_id, flores=lang, vocab_size=lm.vocab_size, max_ctx=lm.max_ctx,
                byte_level=lm.byte_level, bos_id=lm.bos_id, n_sentences=len(S),
                n_scored=int(sents.scored.sum()), load_s=round(t1 - t0, 1),
                score_s=round(t2 - t1, 1), torch=torch.__version__,
                date=time.strftime("%Y-%m-%d %H:%M"))
    meta_p.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    del lm


def clear_cache() -> None:
    """Delete the whole hub cache. Newer huggingface_hub keeps files in a shared
    blobs/ store, so deleting one model's folder alone does not free the space."""
    from huggingface_hub import constants
    shutil.rmtree(constants.HF_HUB_CACHE, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--set", choices=["goldfish", "parallelm"])
    ap.add_argument("--keep-cache", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(10)
    models = list(a.models)
    if a.set == "goldfish":
        models += goldfish_models()
    elif a.set == "parallelm":
        models += parallelm_models()
    for m in models:
        try:
            run_one(m, a.keep_cache)
        except Exception as e:  # keep going; log failures
            print(f"FAIL {m}: {e!r}", flush=True)
        finally:
            if not a.keep_cache:
                clear_cache()


if __name__ == "__main__":
    main()
