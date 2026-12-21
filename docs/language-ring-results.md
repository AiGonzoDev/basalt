# DFlash 2 ring transfer at 128K

RTX 5090 at 425 W, Qwen4-35B-A3B-NVFP4, Basalt 0.10.0 fork, DFlash 2 spec 8, INT8 KV, all_code and union in both arms. One slot, greedy, seed 418. A retains independent dynamic token rings. B transfers the last active FIFO and filters out IDs already present in the new static tier. [Setup and commands](language-packs.md#transferring-the-draft-ring).

Each process started with a document of Basalt sources and a six-field schema. A primer on the last language in the order seeded its ring. Each of the next 11 turns switched languages and appended the actual previous answer to one conversation. The first pair ran B then A, the reverse pair ran A then B. Order was ru en ar fr hi el ja he ko th zh and its reverse. Every measured turn resumed the live history. The primary runs used 128,399 to 130,872 input tokens and generated 192 tokens per turn, reaching 131,064 tokens before the engine's eight reserved positions. No primer counts are included.

| Session | A tok/s | B tok/s | A accepted / offered | B accepted / offered | A rate | B rate |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 729.33 | 729.33 | 1508 / 2183 | 1508 / 2183 | 69.079% | 69.079% |
| Reverse | 812.37 | 812.59 | 1597 / 2380 | 1597 / 2380 | 67.101% | 67.101% |
| Both | 768.62 | 768.71 | 3105 / 4563 | 3105 / 4563 | 68.047% | 68.047% |
| Synthetic stress | 969.92 | 980.55 | 380 / 461 | 383 / 471 | 82.430% | 81.316% |

Across the primary 22 switches B retained 10,501 IDs and filtered 143, counting repeats across switches. The source rings contained 348–695 IDs. Every individual draft count matched. The 0.013% difference in throughput is too small to support a speed claim. Median time to first token was 61.8 ms for A and 61.9 ms for B. The regular prompt path can already call DFlash 2 with the entire token prefix, even when KV was reused. That can reduce the benefit of explicitly carrying the previous ring.

The synthetic pair added 1,339 rare field suffixes outside all 11 base lists. Ten of eleven switches had 1,024 source IDs. B retained 10,987 IDs and filtered 21. Outputs ended after 23–74 tokens, reaching 129,392 input tokens on the last turn. Six turns had the same 34-token output. The sample is repetitive and too short to establish a performance improvement. The higher throughput in this pair coincided with lower acceptance. Keep independent rings as the default.

All paired inputs and output token hashes matched across A and B. These are performance tests, not language or correctness evaluations. Rates pool generated tokens over decode time and accepted over offered drafts.

## Primary results by language

| Language | A tok/s | B tok/s | A accepted / offered | B accepted / offered | A rate | B rate |
|---|---:|---:|---:|---:|---:|---:|
| ar | 657.20 | 657.31 | 260 / 420 | 260 / 420 | 61.905% | 61.905% |
| el | 558.54 | 558.71 | 239 / 472 | 239 / 472 | 50.636% | 50.636% |
| en | 783.83 | 783.83 | 287 / 380 | 287 / 380 | 75.526% | 75.526% |
| fr | 1099.66 | 1100.29 | 321 / 382 | 321 / 382 | 84.031% | 84.031% |
| he | 1220.21 | 1220.21 | 328 / 373 | 328 / 373 | 87.936% | 87.936% |
| hi | 853.14 | 853.71 | 297 / 397 | 297 / 397 | 74.811% | 74.811% |
| ja | 733.38 | 733.66 | 278 / 442 | 278 / 442 | 62.896% | 62.896% |
| ko | 1082.30 | 1082.61 | 317 / 377 | 317 / 377 | 84.085% | 84.085% |
| ru | 613.22 | 613.12 | 247 / 432 | 247 / 432 | 57.176% | 57.176% |
| th | 704.59 | 704.07 | 269 / 464 | 269 / 464 | 57.974% | 57.974% |
| zh | 673.33 | 673.45 | 262 / 424 | 262 / 424 | 61.792% | 61.792% |
