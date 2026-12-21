# Language selector cache on RTX 5090

Each comparison uses one Qwen4-35B-A3B-NVFP4 process per setting. The target and DFlash 2 share the original INT8 output head. Stock selector rows stay on the GPU in base mode. Union adds the first tier of each selected vocabulary once. Full puts both complete selector tables on the GPU. Only the active vocabulary is scored.

## Results

Rates pool generated tokens over decode time. Acceptance pools accepted drafts over offered drafts. TTFT is median wall time to the first token on the native protocol. Extra VRAM is the difference in free VRAM after loading relative to base with 11 maps. Peak is whole-device usage sampled every 200 ms including startup. Figures in MiB depend on the allocator, runtime and model. The two match counts are requests with identical output token hashes and requests with identical accepted and offered counters compared to the group's reference.

### 11 languages, stories and reports, vocabulary only

| Cache | Requests | tok/s | Change | Acceptance | TTFT ms | Extra VRAM | Peak | Matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous switcher | 44 | 468.0 | +0.00% | 50.31% | 29.14 | +0 | 24158 | 44/44 |
| Base | 44 | 468.3 | +0.08% | 50.31% | 29.17 | +0 | 24158 | 44/44 |
| Union | 44 | 499.6 | +6.76% | 50.31% | 29.35 | +112 | 24270 | 44/44 |
| Full | 44 | 501.8 | +7.22% | 50.31% | 29.56 | +202 | 24360 | 44/44 |

### 11 languages, Python tasks, Coding C

| Cache | Requests | tok/s | Change | Acceptance | TTFT ms | Extra VRAM | Peak | Matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 22 | 715.1 | +0.00% | 65.41% | 35.46 | +0 | 24158 | 22/22 |
| Union | 22 | 735.0 | +2.77% | 65.41% | 35.77 | +112 | 24270 | 22/22 |
| Full | 22 | 736.8 | +3.03% | 65.41% | 35.56 | +202 | 24360 | 22/22 |

### Russian and English only, Python tasks, Coding C

| Cache | Requests | tok/s | Change | Acceptance | TTFT ms | Extra VRAM | Peak | Matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 8 | 732.0 | +0.00% | 66.70% | 35.54 | -2 | 24156 | 8/8 |
| Union | 8 | 744.8 | +1.74% | 66.70% | 35.44 | +22 | 24180 | 8/8 |

## Interpretation

With just ru_code and en_code, union held 64,520 unique rows, 63.96 MiB including the reverse map. The measured VRAM increase was 24 MiB against the same two-profile base. For all 11 languages, full used 90 MiB more VRAM than union for less than 0.5% extra throughput in both suites. Neither selector placement nor graph reuse changed any paired token hash or acceptance counter.

Choose base if memory is tight. Union scales with the union of selected draft vocabularies. Full uses the same device tables regardless of the list and avoids 242.5 MiB of pinned host tables on this model. Selector GPU sizes include the reverse ID map where present. Base uses 40.29 MiB, union over all languages 148.97 MiB and full 242.50 MiB. Language bias vectors reside on the host. A dense FP32 vector has 248,320 entries, about 0.95 MiB per mode per language. The engine uploads the active bias through its existing sampling path.

## Method

The GPU power limit was 425 W. Basalt 0.10.0, spec 8, greedy, seed 418, KV INT8, PLE in RAM, one slot. The maximum context was 131,072. Input prompts were 30–84 tokens. These results do not measure a filled 128K context, programming correctness or language quality. Each process warmed up on a short Russian request. Languages alternated within each round. The prose runs used 4 rounds of two alternating prompts with a 512-token cap. Programming used two Python prompts capped at 384 tokens, two rounds across all languages or four rounds for just Russian and English. Compare within each group. Single runs in fixed order have no formal uncertainty bounds.

Use [the benchmark harness](../tools/bench_language_packs.py) with [these setup instructions](language-packs.md). Set BASALT_LANGUAGE_SELECTOR to base, union or full. Use the previous binary from 7b97a10 for the first row only. The coding directory contains just the vocabulary and Coding C files.

```sh
export BASALT_LANGUAGES=all
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$PROFILES" --modes vocab --rounds 4
export BASALT_LANGUAGES=all_code
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$CODE_ONLY" --code --modes coding --tokens 384
export BASALT_LANGUAGES=ru_code,en_code
python3 tools/bench_language_packs.py bin/basalt "$MODEL" "$PACKS" --profiles "$CODE_ONLY" --code --modes coding --tokens 384 --only ru,en --rounds 4
```
