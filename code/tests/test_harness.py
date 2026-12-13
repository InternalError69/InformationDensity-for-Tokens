"""Sanity tests for the surprisal harness (run: .venv/bin/pytest code/tests -q).

Uses one small model per family. Checks:
1. Harness surprisal == the model's own loss (HF labels path), per sentence.
2. Batched scoring == one-sentence-at-a-time scoring.
3. Surprisals are finite and >= 0.
4. Per-token byte counts add up to the sentence's UTF-8 length (±1 for a
   sentencepiece dummy-prefix space).
5. Word mapping: every word gets >= 1 token; pure-space tokens attach forward.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import LN2, _word_index, load, score  # noqa: E402

FLORES = Path(__file__).resolve().parents[2] / "data/flores200_dataset/devtest"
MODELS = ["goldfish-models/eng_latn_1000mb", "parallelm/gpt2_small_DE_bpe_32768_parallel10_42",
          "parallelm/gpt2_small_DE_unigram_32768_parallel10_42"]
LANG = {"goldfish-models/eng_latn_1000mb": "eng_Latn"}


def sents(model_id, k=12):
    lang = LANG.get(model_id, "deu_Latn")
    return (FLORES / f"{lang}.devtest").read_text(encoding="utf-8").splitlines()[:k]


@pytest.fixture(scope="module", params=MODELS)
def lm(request):
    return load(request.param)


def test_matches_model_loss(lm):
    S = sents(lm.model_id, 4)
    _, st = score(lm, S)
    for i, s in enumerate(S):
        ids = torch.tensor([[lm.bos_id] + lm.tok.encode(s, add_special_tokens=False).ids])
        with torch.no_grad():
            loss = lm.model(input_ids=ids, labels=ids).loss.item()   # mean nats over n tokens
        n = ids.shape[1] - 1
        assert math.isclose(st.total_bits[i], loss * n / LN2, rel_tol=1e-4)


def test_batch_equals_single(lm):
    S = sents(lm.model_id, 8)
    t_all, _ = score(lm, S)
    for i in (0, 5):
        t_one, _ = score(lm, [S[i]])
        a = t_all[t_all.sent_id == i].surprisal_bits.to_numpy()
        b = t_one.surprisal_bits.to_numpy()
        assert len(a) == len(b)
        assert abs(a - b).max() < 1e-3


def test_finite_nonneg_and_bytes(lm):
    S = sents(lm.model_id)
    t, st = score(lm, S)
    assert (t.surprisal_bits >= 0).all() and t.surprisal_bits.notna().all()
    ok = st[st.scored]
    assert ((ok.token_bytes_sum - ok.n_bytes).abs() <= 1).all(), ok[["n_bytes", "token_bytes_sum"]]


def test_word_index():
    text = "Hello  wide world"
    offs = [(0, 5), (5, 6), (6, 7), (7, 11), (11, 17)]
    assert _word_index(text, offs) == [0, 1, 1, 1, 2]
