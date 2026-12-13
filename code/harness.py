"""Per-token surprisal harness.

score(model_id, sentences) -> (tokens DataFrame, sentences DataFrame)

Every surprisal comes from a model scored with its OWN tokenizer.
Each sentence is scored independently, conditioned only on the model's BOS token.
Surprisal unit: bits  (= -log2 p(token | BOS, previous tokens)).

Tokenizers are loaded from the repo's raw `tokenizer.json` with the `tokenizers`
library (transformers 5.x cannot build Goldfish's AlbertTokenizer; the raw file
encodes identically to the original sentencepiece model — checked 2026-12-11).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

LN2 = float(np.log(2.0))


@dataclass
class LoadedModel:
    model_id: str
    model: torch.nn.Module
    tok: Tokenizer
    bos_id: int
    max_ctx: int          # max positions incl. BOS
    byte_level: bool      # GPT-2 style byte-level BPE (each token char = 1 byte)
    vocab_size: int


def load(model_id: str) -> LoadedModel:
    cfg = json.load(open(hf_hub_download(model_id, "config.json")))
    tok = Tokenizer.from_file(hf_hub_download(model_id, "tokenizer.json"))
    bos_id = cfg.get("bos_token_id")
    if bos_id is None:
        raise ValueError(f"{model_id}: no bos_token_id in config")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.eval()
    tj = json.load(open(hf_hub_download(model_id, "tokenizer.json")))
    byte_level = "ByteLevel" in json.dumps(tj.get("pre_tokenizer")) or "ByteLevel" in json.dumps(tj.get("decoder"))
    return LoadedModel(model_id, model, tok, int(bos_id), int(cfg.get("n_positions", 1024)),
                       byte_level, int(cfg["vocab_size"]))


def _token_bytes(tok_str: str, byte_level: bool) -> int:
    """UTF-8 bytes of text a token covers (leading-space markers count as 1 byte)."""
    if byte_level:
        return len(tok_str)                       # GPT-2 byte alphabet: 1 char = 1 byte
    m = re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", tok_str)
    if m:                                         # sentencepiece byte fallback
        return 1
    return len(tok_str.replace("▁", " ").encode("utf-8"))


_WORD = re.compile(r"\S+")


def _word_index(text: str, offsets: list[tuple[int, int]]) -> list[int]:
    """Map each token to a whitespace-delimited word.

    A token belongs to the word containing its first non-space character.
    A pure-space token (e.g. a lone '▁') belongs to the NEXT word, because it
    predicts that word's start. Returns -1 if no word follows.
    """
    spans = [m.span() for m in _WORD.finditer(text)]
    starts = [s for s, _ in spans]
    out = []
    for (s, e) in offsets:
        i = s
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            out.append(-1)
            continue
        # word whose span contains i, else the next word starting after i
        w = int(np.searchsorted(starts, i, side="right") - 1)
        if w < 0 or not (spans[w][0] <= i < spans[w][1]):
            w = int(np.searchsorted(starts, i, side="left"))
            w = w if w < len(spans) else -1
        out.append(w)
    return out


@torch.no_grad()
def score(lm: LoadedModel, sentences: list[str], token_budget: int = 1024
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score sentences. Returns per-token and per-sentence tables.

    Sentences longer than the context (max_ctx - 1 text tokens) are NOT scored;
    they are reported with scored=False so analyses can drop them consistently.
    """
    encs = [lm.tok.encode(s, add_special_tokens=False) for s in sentences]
    limit = lm.max_ctx - 1
    order = sorted(range(len(sentences)), key=lambda i: len(encs[i].ids))

    tok_rows, sent_rows = [], []
    batch: list[int] = []

    def flush(batch):
        if not batch:
            return
        L = max(len(encs[i].ids) for i in batch) + 1
        ids = torch.zeros((len(batch), L), dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for r, i in enumerate(batch):
            seq = [lm.bos_id] + encs[i].ids
            ids[r, :len(seq)] = torch.tensor(seq)
            att[r, :len(seq)] = 1
        logits = lm.model(input_ids=ids, attention_mask=att).logits  # (B, L, V)
        logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tgt = ids[:, 1:]
        lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)            # (B, L-1) nats
        for r, i in enumerate(batch):
            n = len(encs[i].ids)
            s_bits = (-lp[r, :n] / LN2).numpy()
            e = encs[i]
            words = _word_index(sentences[i], e.offsets)
            nbytes = [_token_bytes(t, lm.byte_level) for t in e.tokens]
            for p in range(n):
                tok_rows.append((i, p, e.ids[p], float(s_bits[p]), nbytes[p], words[p]))
            sent_rows.append((i, True, n, len(sentences[i].encode("utf-8")),
                              len(sentences[i]), float(s_bits.sum()), sum(nbytes)))

    cur = 0
    for i in order:
        n = len(encs[i].ids)
        if n == 0 or n > limit:
            sent_rows.append((i, False, n, len(sentences[i].encode("utf-8")),
                              len(sentences[i]), float("nan"), 0))
            continue
        if batch and (len(batch) + 1) * (n + 1) > token_budget:
            flush(batch)
            batch = []
        batch.append(i)
    flush(batch)

    toks = pd.DataFrame(tok_rows, columns=["sent_id", "pos", "token_id", "surprisal_bits",
                                           "n_bytes", "word_idx"])
    sents = pd.DataFrame(sent_rows, columns=["sent_id", "scored", "n_tokens", "n_bytes",
                                             "n_chars", "total_bits", "token_bytes_sum"])
    return (toks.sort_values(["sent_id", "pos"]).reset_index(drop=True),
            sents.sort_values("sent_id").reset_index(drop=True))
