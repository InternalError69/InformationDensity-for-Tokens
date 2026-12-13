"""Model inventories + model -> FLORES-200 language code mapping."""
from __future__ import annotations

import json
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

FLORES = Path(__file__).resolve().parents[1] / "data/flores200_dataset/devtest"

PARALLELM_LANGS = {"AR": "arb_Arab", "DE": "deu_Latn", "EN": "eng_Latn", "FI": "fin_Latn",
                   "FR": "fra_Latn", "KO": "kor_Hang", "PL": "pol_Latn", "RU": "rus_Cyrl",
                   "TR": "tur_Latn", "ZH": "zho_Hans"}
PARALLELM_ALGOS = ["bpe", "unigram", "superbpe"]
PARALLELM_VOCABS = [8192, 32768, 49152, 65536, 81920]

# Goldfish macrolanguage codes -> the FLORES individual-language variety (state in paper).
GOLDFISH_MACRO = {"aze_latn": "azj_Latn", "lav_latn": "lvs_Latn", "mon_cyrl": "khk_Cyrl",
                  "msa_latn": "zsm_Latn", "nep_deva": "npi_Deva", "pus_arab": "pbt_Arab",
                  "sqi_latn": "als_Latn", "swa_latn": "swh_Latn", "uzb_latn": "uzn_Latn"}
# Skipped: duplicate of an exact match (fas->pes, nor->nob, fil->tgl), script not in FLORES
# (bos_cyrl, srp_latn), or language not in FLORES (kaa_cyrl, lat_latn).
GOLDFISH_SKIP = {"fas_arab", "nor_latn", "fil_latn", "bos_cyrl", "srp_latn", "kaa_cyrl", "lat_latn"}


@lru_cache(None)
def _flores_lower() -> dict[str, str]:
    return {p.stem.lower(): p.stem for p in FLORES.glob("*.devtest")}


def flores_code(model_id: str) -> str:
    m = re.match(r"parallelm/gpt2_\w+?_([A-Z]{2})_", model_id)
    if m:
        return PARALLELM_LANGS[m.group(1)]
    m = re.match(r"goldfish-models/(\w+?_\w+?)_\d+mb$", model_id)
    if m:
        code = m.group(1)
        if code in GOLDFISH_MACRO:
            return GOLDFISH_MACRO[code]
        return _flores_lower()[code]
    raise KeyError(model_id)


def parallelm_models() -> list[str]:
    return [f"parallelm/gpt2_small_{L}_{a}_{v}_parallel10_42"
            for a in PARALLELM_ALGOS for v in PARALLELM_VOCABS for L in PARALLELM_LANGS]


def goldfish_models(size: str = "1000mb") -> list[str]:
    url = f"https://huggingface.co/api/models?author=goldfish-models&limit=2000&search=_{size}"
    ids = sorted(m["id"] for m in json.load(urllib.request.urlopen(url)))
    out = []
    for i in ids:
        code = i.split("/")[1].removesuffix(f"_{size}")
        if code in GOLDFISH_SKIP:
            continue
        if code in GOLDFISH_MACRO or code in _flores_lower():
            out.append(i)
    return out
