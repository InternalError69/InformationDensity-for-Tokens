# Exploratory checks: plan written before running (2026-12-13)

These checks were designed **after** seeing the pre-registered results (`tests.json`), to probe why sentence-level
quality worsens as vocabulary grows. They are exploratory and are reported as such.

Already known when writing this: all `parallel10` results. For the larger-data models, only the model card of EN BPE 32768
was read (its own validation loss), plus training-set sizes and configurations. No FLORES score of any larger-data model
had been computed.

## Check A: does more training text shrink the cost of a larger vocabulary?
- Models: `parallelm` GPT-2 small, EN, AR, ZH x BPE, Unigram, SuperBPE x vocab 32768, 65536 x three training sizes:
  `parallel10`, `parallel3-100`, `parallel3` (about 29M, 132M and 507M training tokens for EN BPE 32768). Same architecture,
  10 epochs. 36 new models plus 18 already scored.
- Measure: cost = % change in mean sentence bits from vocab 32768 to 65536, per language x algorithm (9 cells) and size.
  Sentences too long for any of the 54 models are dropped from all.
- Prediction A1 (main): cost is lower with `parallel3` than with `parallel3-100` in >= 8 of 9 cells (sign test p = .02).
  These two share a corpus family, so this is the cleanest contrast.
- Prediction A2: cost falls in order across all three sizes in a majority of cells. `parallel10` has a different mix of
  sources, so this is weaker evidence.
- If A1 fails, too little training text is not supported as the explanation at this scale.
- Limits: tokenizers are retrained per corpus; one seed; three languages; 32768 to 65536 only.

## Check B: does the extra surprisal sit on rare tokens?
- Models: the existing `parallel10` models, vocab 8192 vs 81920, 30 cells. No new scoring.
- Each sentence is cut at the byte positions where both tokenizations have a boundary. Each span gets
  excess = bits(81920) - bits(8192), so both models are compared on identical text.
- Rarity proxy: token id in the 81920 vocabulary. BPE and SuperBPE ids follow merge order, Unigram ids follow estimated
  probability, so a higher id means a rarer token. Spans are grouped by their highest id: < 8192, 8192-32767, 32768-49151,
  49152-65535, >= 65536.
- Prediction B1: mean excess per span rises with the rarity group (Spearman > 0 over the five groups) in >= 20 of 30 cells.
- Prediction B2: the rarest group has positive mean excess in >= 20 of 30 cells.
- Limits: ids only approximate training frequency; context before a span also differs between the models.
