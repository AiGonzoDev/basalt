# Per-request Qwen4 language packs

This fork can switch DFlash 2 draft IDs and target logit bias between requests on a single INT8 indexed head. Use one GPU and `--max-running 1`. Every language has an independent 1,024-token context ring. The target and drafter share the same INT8 weights and scales. The default selector uses its original GPU cache and mapped host tables on misses. Switching waits for outstanding draft scratch only. Captured solo head graphs are parked by vocabulary map, and batch graph keys include the map ID. The existing limit of 16 batch graphs still applies. The model stays loaded.

Generate profiles **from the same pack** using [llm-language-packs](https://github.com/AiGonzoDev/llm-language-packs/blob/main/BIAS.md). In that project's Python environment, set BASALT to this checkout and run from the language pack repository.

```sh
PYTHONPATH="$BASALT/tools" python3 qwen_draft_vocab.py "$MODEL" ./profiles --language all --profile both
BASALT_LANGUAGE_PACKS="$PWD/profiles" "$BASALT/bin/basalt" serve "$MODEL" --drafter dflash2 --max-running 1 --max-context 131072 --kv int8
```

Set these variables on the native engine process. Use a trusted directory. Without `BASALT_LANGUAGE_PACKS` the feature is off. Each selected language needs its own `.bin` and `.coding.bias.json`. General mode also needs `.bias.json`. ID bounds cannot establish tokenizer identity. Restart to replace files. The engine advertises `INFO language_packs=1` when available.

## Limit memory use

See [RTX 5090 throughput, acceptance and memory measurements](language-cache-results.md).

| BASALT_LANGUAGES | Files loaded |
| --- | --- |
| `all` (default) | 11 vocabularies, General D and Coding C |
| `all_code` | 11 vocabularies, Coding C only |
| `ru_code,en_code` | Two vocabularies and two Coding C profiles |
| `ru,en` | Two vocabularies and both bias modes |
| `ru_code,fr` | Russian Coding C, French D and C |

For a coding-only server generate a new directory and start with the following options.

```sh
PYTHONPATH="$BASALT/tools" python3 qwen_draft_vocab.py "$MODEL" ./code-packs --language all --profile coding
BASALT_LANGUAGE_PACKS="$PWD/code-packs" BASALT_LANGUAGES=all_code BASALT_LANGUAGE_SELECTOR=union \
  "$BASALT/bin/basalt" serve "$MODEL" --drafter dflash2 --max-running 1 --max-context 131072 --kv int8
```

Choose the device selector cache independently. The selected vocabularies share both the output head and one pair of selector tables. Only the active draft list plus its context rows is scored.

| BASALT_LANGUAGE_SELECTOR | Device rows | Pinned host tables |
| --- | --- | --- |
| `base` (default) | Startup vocabulary | Full |
| `union` | Startup vocabulary plus selected first tiers, deduplicated | Full |
| `full` | All rows regardless of language list | None |

Use `base` on tight VRAM budgets. `union` scales with the selected languages. `full` can free pinned system RAM at the cost of more GPU memory. Larger allocations can displace experts or KV capacity. Inspect the startup line containing `language selector` for actual table sizes. These figures exclude graph allocations and runtime scratch.

## Chat Completions

Coding example for either `all_code` or `ru_code,en_code`

```json
{"model":"qwen4","language_profile":"ru_code","messages":[{"role":"user","content":"Напиши функцию Python и объясни сложность."}]}
```

The suffix `_code` is shorthand for `language_mode=coding`. For coding-only languages a bare language name also selects C. Explicit general mode in HTTP is rejected when D is unavailable. Use `language_mode=vocab` with the bare name to skip target bias. A language omitted at startup cannot be selected by a request.

General example for `all`

```json
{"model":"qwen4","language_profile":"ru","language_mode":"general","messages":[{"role":"user","content":"Расскажи о ночном поезде."}]}
```

Supported codes are ar, el, en, fr, he, hi, ja, ko, ru, th and zh. Modes are general (default D), coding (C) and vocab (draft IDs only). Request logit_bias entries override individual profile entries, including explicit zero. Omit both language fields to restore the startup vocabulary and ordinary request bias. Native GEN accepts `language_profile=ru.coding`. Bias applies throughout generation. MTP, DMTP and concurrent mixed-language batches are outside this implementation.

## Transferring the draft ring

`BASALT_LANGUAGE_RING=independent` (A, default) keeps a separate FIFO per language. Set `BASALT_LANGUAGE_RING=fifo` (B) to replace the next map's dynamic rows with the current FIFO when switching languages during a direct live conversation continuation. The transfer preserves age order, skips IDs already covered by the destination base tier and refreshes all 1,024 dynamic IDs (4 KiB, including cleared slots). The engine can still add prompt and anchor IDs after transfer. There are no frequency counters.

`BASALT_LANGUAGE_RING=c1` (C1) carries the same FIFO as B. After the transfer, it sets negative profile biases on dynamic IDs to zero in the current request's target bias vector. Explicit request overrides, token bans, positive values and the stored profiles are unchanged. This snapshot precedes the new prompt read. Tokens added while reading the new prompt or generating the answer can only benefit on a subsequent live turn. The first request, vocab-only mode and requests without a profile receive no correction. A log line with `c1 neutralized=N` counts changed IDs when tracing is enabled.

Use B or C1 with one active conversation and prompt caching enabled. A fresh request, checkpoint rewind or restore from a different conversation clears the incoming dynamic rows in both variants. Reusing the same map during a direct continuation keeps its FIFO. Set `BASALT_LANGUAGE_RING_TRACE=1` for transfer counts in stderr. No token IDs are logged by this switch.

Run each arm in a fresh process. The harness selects all_code, union and one slot. It appends actual assistant tokens to the same history, leaving room for subsequent turns. Add `--reverse` for the reverse order or `--stress` for a synthetic rare-field catalog.

```sh
python3 tools/bench_language_ring.py bin/basalt "$MODEL" "$PACKS" "$CODE_ONLY" --ring independent
python3 tools/bench_language_ring.py bin/basalt "$MODEL" "$PACKS" "$CODE_ONLY" --ring fifo
python3 tools/bench_language_ring.py bin/basalt "$MODEL" "$PACKS" "$CODE_ONLY" --ring c1
```

Add `--save-text` to retain generated text for a manual review. Each output row includes the exact schema keys found in the answer and a separate function-name check. Add `--copy-keys --tokens 96` for a JSON array control with the same six field names and a different rotation each turn. The `strict` field checks the entire parsed array including order. Exclude turn 0 from comparisons. Verify input hashes before treating later turns as matched pairs because every arm carries its own actual responses.

### Measuring missing DFlash 2 tokens

Use a single running slot, greedy verification, a listed head and no grammar or script filtering. Use fresh output names because Basalt appends to the window log.

```sh
for order in forward reverse
do
    extra=""
    if [ "$order" = reverse ]; then extra=--reverse; fi
    python3 tools/bench_language_ring.py bin/basalt "$MODEL" "$PACKS" "$CODE_ONLY" \
        --ring independent --vocab-diag "$order.windows" $extra \
        > "$order.jsonl" 2> "$order.log" || exit 1
done
python3 tools/dflash2_vocab_report.py forward reverse
```

The harness sets `BASALT_DFLASH2_VOCAB_DIAG=1` and passes `--draft-log`. Each DF2VOC stderr line records the position, proposal length, accepted prefix length and the target's tier at each checked position. B means base, R means dynamic ring and O means absent from both. The trace contains no token IDs. Logging adds host work, so use clean runs for speed comparisons.

The report excludes the primer. For each profile, B, R and O count **first rejections**. The OOV share is O / (B + R + O), undefined when all proposals match. The tail after a rejection cannot be classified because it depends on an incorrect prefix. Other proposals such as suffix lookup are outside these counters. The report checks the neural window sequence against the matching .windows file when present. Positions are one-based and count only reached predictions. Missing tokens could not be selected by the listed head, but adding them does not guarantee a correct prediction.

[Identifier and throughput results for A, B and C1](language-ring-c1.md)

[Measured transfer counts, speed and acceptance](language-ring-results.md)

## Reproduce the comparison

Run from the Basalt checkout with the same model, tools and suite for both binaries. Use `--code --modes coding` to run the programming prompts, or `--only ru,en` to limit the run to two languages. The harness writes JSON lines with response hashes, prompt length, decode milliseconds and draft counters. It drives the native protocol directly.

```sh
python3 tools/bench_language_packs.py "$STOCK" "$MODEL" "$PACKS" > baseline.jsonl
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$PROFILES" > live_test.jsonl
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$PROFILES" --modes stock > live_stock.jsonl
python3 tools/bench_language_packs.py "$STOCK" "$MODEL" "$PACKS" --only ru --rounds 4 --fixed "$PROFILES/ru.bin" > fixed_ru.jsonl
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --only ru --rounds 4 --profiles "$PROFILES" --modes vocab > hot_ru.jsonl
```
