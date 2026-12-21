# Qwen4 language switch benchmark

RTX 5090, Qwen4-35B-A3B-NVFP4, Basalt 0.10.0 fork at 65d4735 and patch cfa33a1. DFlash 2, spec 8, KV INT8, PLE in RAM, one slot. Maximum context 131,072. Actual prompts had 30–84 tokens. Greedy, seed 418, up to 512 output tokens, no prompt cache. One story and one report per language from the pack suite with French added in the harness. These are exploratory measurements. Coding C uses the same prompts as General D so this does not evaluate programming quality.

Each cell gives generated tokens per decode second / accepted drafts as a percentage of offered drafts. Both metrics use pooled totals. The patched process cycled stock, vocab, D, C on stories and reversed mode order on reports. Warm-up requests are excluded.

| Language | Original | Patched stock during switches | Vocab | General D | Coding C |
|---|---:|---:|---:|---:|---:|
| all | 442.8/51.7 | 442.7/48.9 | 460.2/55.4 | 444.8/56.2 | 440.8/56.1 |
| ar | 506.8/55.2 | 505.8/52.3 | 544.1/61.4 | 525.1/60.3 | 526.1/60.8 |
| el | 372.4/38.9 | 372.7/37.0 | 408.5/48.2 | 393.0/47.9 | 387.4/47.9 |
| en | 581.5/70.5 | 582.0/64.6 | 579.5/65.2 | 623.2/70.9 | 570.6/69.5 |
| fr | 470.3/54.6 | 467.6/54.1 | 471.4/56.7 | 459.0/58.6 | 453.8/57.0 |
| he | 390.9/43.1 | 393.4/40.7 | 394.3/43.2 | 378.1/43.6 | 377.8/44.0 |
| hi | 456.0/54.1 | 455.4/50.6 | 531.2/64.8 | 511.1/63.9 | 504.9/63.6 |
| ja | 476.8/55.9 | 475.1/53.1 | 470.2/57.3 | 449.1/57.1 | 448.8/57.3 |
| ko | 444.4/56.1 | 444.4/53.8 | 454.8/57.3 | 441.5/60.1 | 436.4/60.8 |
| ru | 461.7/49.0 | 463.6/48.9 | 470.0/53.5 | 452.2/53.7 | 450.5/54.3 |
| th | 388.7/44.1 | 386.6/38.5 | 396.0/45.4 | 383.4/48.2 | 383.9/48.5 |
| zh | 379.9/45.3 | 380.8/43.5 | 401.8/55.3 | 385.5/53.6 | 407.5/55.7 |

A separate stock-only pass with profiles resident gave 443.6 tok/s and 51.7% acceptance. The interleaved stock run had a different draft history and 48.9% acceptance. All 22 stock outputs and all 22 vocab-only outputs matched the unmodified binary by token hash. General D matched 16/22, Coding C matched 11/22. Output differences alone say nothing about quality.

In a separate Russian-only check with four requests per process, a fixed --draft-vocab achieved 498.8 tok/s versus 472.7 for the resident Russian map. All four hashes and both counters per request were identical (51.4% acceptance pooled). The dynamic variant ran 5.2% slower even while staying on Russian. Investigate selector cache coverage before attributing this to switching. Startup reported one 509,552,640-byte INT8 head in both builds, with 10,890 versus 10,886 MiB free after load.

See [reproduction commands](language-packs.md#reproduce-the-comparison).
