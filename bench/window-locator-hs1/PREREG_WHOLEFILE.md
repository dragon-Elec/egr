# Pre-registration: judge-input width beyond the chunker cap (whole-file arms)

Written **before** any inference. The token distribution below was the first
thing measured (no model loaded), per the brief.

## The unmeasured region

Every prior width result sits below the chunker cap: slices 110–400 words all
give 45 found@10 (`REPORT_WIDTH.md`); whole-chunk judging is a null for both
judges; budget packing is a null (`REPORT_PACK_COREB.md`). **Judge input above
~510 tokens — i.e. the whole FILE — has never been measured.** The user's
directive is to break that rule.

## Token distribution (measured first, no inference)

`wholefile_dist.json`, potion tokenizer, `no_truncation`:

| corpus | unit | n | median | p90 | max | >510 | >2048 |
|---|---|---:|---:|---:|---:|---:|---:|
| probe | file | 42 | 78 | 263 | **5784** | 3 | **1** |
| probe | **per candidate** | 1071 | 82 | 1260 | 5784 | 173 | **57 (5.3 %)** |
| CoREB | file (= doc) | 900 | 254 | 673 | **1469** | 171 | **0** |

**Two consequences, recorded before spending inference:**

1. **On CoREB no file reaches 2048 tokens.** W1's fallback never fires, and W1
   and W2 are therefore *the same arm* on that corpus. They are still run as two
   arms so the report can state that they are identical rather than assert it.
2. **On the probe, W1's fallback fires for 5.3 % of candidates** (57/1071) —
   those are the `dmesg.log`/`syslog.log`-style files whose concatenated chunks
   exceed 2048. W1 therefore mixes "whole file" with "today's slice" on exactly
   those candidates, which is a real difference from W2 and is reported as a
   confound rather than hidden.

## Arms

| arm | judge text per candidate |
|---|---|
| **W1 whole-file** | the parent file's chunks concatenated IN ORDER with `"\n"`. If that exceeds **2048 tokens**, fall back to today's shipped text (head slice of the per-file-capped chunk). Fallbacks counted and reported. |
| **W2 head-2048** | the first **2048 tokens** of the ordered whole file, uniformly — no fallback. That is the file's real opening (imports/decls/main), the identity context the packing report found was being dropped. |

Ceremony unchanged (hs1's own pair template `<bos> q <eos> doc <eos>`; no
prefixes). **One judge draw per candidate** in every arm. Token ceiling is
**2048** — `src/limits.rs`'s judge ceiling, NOT the model's 8192
`max_position_embeddings`: the shipped guard is what a real run would enforce,
so measuring past it would measure a configuration that cannot ship.

Short/single-chunk candidates are NOT special-cased: their whole file *is* the
chunk, so W1/W2 naturally give them today's text. That is deliberate — it keeps
"one draw per candidate" exact and avoids a special case that would be the thing
under test.

## Gates (pre-registered)

**Probe:** found@10 ≥ 46 **AND** top1 ≥ 36, against banked A (36 top1 / 40 top3
/ 45 found@10 / .8133 MRR).

**CoREB:** found@10 must **exceed 103** with **non-overlapping Wilson 95 % bands**
**AND** top1 must not fall below 64 outside the band — the same rule that failed
`pick` and `pack`.

**Wiring discussion requires BOTH corpora to pass.** One pass and one null is a
documented null; the token-limit question is then closed at **140, 510, and
whole-file**.

## Named forbidden moves (decided now, not after seeing numbers)

- No slice-width sweep (110/140/256/400/510/...). The width axis is closed.
- No third arm.
- No budget variants, no separator variants, no "W1 without fallback" rerun.
- No raising the ceiling above 2048 to chase a win.

If both arms fail both corpora, the report says the dilution prior held and the
width question is closed.

## Reporting obligations

- Arm tables with **Wilson 95 % bands** and **paired McNemar on top1** against
  the banked baseline (a raw +N is not evidence; the packing lane showed +5 net
  at p = 0.38).
- **W1 fallback count** on the probe (expected 57 of 1071) and the note that it
  is 0 on CoREB.
- **Candidate-set parity**: CoREB pairs/query must match the banked 15/q pattern.
- `max_pair_tokens` per arm; the truncation trap (`n==512` count) asserted.
- Actual wall time.
- `document_digest` is untouched and must stay so: judge-input text is exempt by
  the `document_digest` rule (a judge reads text, it embeds nothing —
  `src/ceremony.rs`; memory #3147 precedent). Cited in the report so a future
  reader does not "fix" it.

## Cost estimate, stated before the run

A 2048-token pair is ~8× a 256-token pack pair. The CoREB pack sweep was 400 s
for 120 q × 2 arms at 256 tokens; at 2048 the same shape is **~40 min**, and the
probe (50 q × 2 arms, mostly short files) much less. The sweep is bounded by
`timeout` and sentinel-wrapped.
