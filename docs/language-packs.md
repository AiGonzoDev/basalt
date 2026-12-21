# Per-request Qwen4 language packs

This fork can switch DFlash 2 draft IDs and target logit bias between requests on a single INT8 indexed head. Use one GPU and `--max-running 1`. Every language has an independent 1,024-token context ring. The target and drafter share the same INT8 weights and scales. The selector keeps its original GPU cache and uses the existing mapped host codebooks on misses. Switching drains outstanding work and invalidates graphs that captured the previous map. The model stays loaded.

Generate profiles **from the same pack** using [llm-language-packs](https://github.com/AiGonzoDev/llm-language-packs/blob/main/BIAS.md). In that project's Python environment, set BASALT to this checkout and run from the language pack repository.

```sh
PYTHONPATH="$BASALT/tools" python3 qwen_draft_vocab.py "$MODEL" ./profiles --language all --profile both
BASALT_LANGUAGE_PACKS="$PWD/profiles" "$BASALT/bin/basalt" serve "$MODEL" --drafter dflash2 --max-running 1 --max-context 131072 --kv int8
```

Set the environment variable on the native engine process. Use a trusted directory with all 11 .bin files and both .bias.json and .coding.bias.json for each language. ID bounds cannot establish tokenizer identity. Restart to replace files. The engine advertises `INFO language_packs=1` when available.

Chat Completions example

```json
{"model":"qwen4","language_profile":"ru","language_mode":"general","messages":[{"role":"user","content":"Расскажи о ночном поезде."}]}
```

Supported codes are ar, el, en, fr, he, hi, ja, ko, ru, th and zh. Modes are general (default D), coding (C) and vocab (draft IDs only). Request logit_bias entries override individual profile entries, including explicit zero. Omit both language fields to restore the startup vocabulary and ordinary request bias. Native GEN accepts `language_profile=ru.coding`. Bias applies throughout generation. MTP, DMTP and concurrent mixed-language batches are outside this implementation.

## Reproduce the comparison

Run from the Basalt checkout with the same model, tools and suite for both binaries. The harness writes JSON lines with response hashes, prompt length, decode milliseconds and draft counters. It drives the native protocol directly.

```sh
python3 tools/bench_language_packs.py "$STOCK" "$MODEL" "$PACKS" > baseline.jsonl
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$PROFILES" > live_test.jsonl
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$PROFILES" --modes stock > live_stock.jsonl
python3 tools/bench_language_packs.py "$STOCK" "$MODEL" "$PACKS" --only ru --rounds 4 --fixed "$PROFILES/ru.bin" > fixed_ru.jsonl
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --only ru --rounds 4 --profiles "$PROFILES" --modes vocab > hot_ru.jsonl
```
