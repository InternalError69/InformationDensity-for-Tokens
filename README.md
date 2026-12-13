# InformationDensity-for-Tokens

How much information does a token carry? Per-token surprisal across languages, tokenizer algorithms and vocabulary sizes.

- `preregistration.md`: predictions, metrics and tests, committed before analysis.
- `code/harness.py`: `score(model, sentences)` returns per-token surprisal (bits), byte counts and word alignment for any Hugging Face causal LM and its own tokenizer.
- `code/run.py`: scores FLORES-200 devtest with the Goldfish (`*_1000mb`) and `parallelm` (parallel10, GPT-2 small) models.
- `code/tests/`: checks that summed surprisal matches each model's own loss, that batched and single scoring agree, and that byte and word alignment is correct.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
# FLORES-200: https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz -> data/flores200_dataset/
.venv/bin/python -m pytest code/tests
.venv/bin/python code/run.py --set parallelm
.venv/bin/python code/run.py --set goldfish
```

Runs on CPU (about 75 s per model including download).
