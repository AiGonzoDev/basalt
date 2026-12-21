# DFlash 2 ring transfer and identifier recall

RTX 5090, Qwen4-35B-A3B-NVFP4, Basalt 0.10.0 fork, spec 8, int8 KV, PLE in RAM, one slot, all_code + union. Temperature 0, seed 418. Each run starts a new process and keeps one growing 131072-token session. The primer is excluded. The normal coding runs start at 128399 or 128402 input tokens and reach 130872. Each measured request changes language and coding bias. See [commands](language-packs.md).

A keeps independent rings. B transfers a filtered FIFO. C1 also clears negative profile bias on retained IDs once per switch. Request overrides win.

| Task | Arm | Decode tok/s | Acceptance | Accepted / offered | Keys | All six | Function | Ordered JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Coding | A | 768.96 | 68.047% | 3105/4563 | 120/132 | 15/22 | 13/22 | - |
| Coding | B | 768.87 | 68.047% | 3105/4563 | 120/132 | 15/22 | 13/22 | - |
| Coding | C1 | 768.54 | 68.047% | 3105/4563 | 120/132 | 15/22 | 13/22 | - |
| Rare catalog | A | 971.71 | 82.43% | 380/461 | 0/66 | 0/11 | 0/11 | - |
| Rare catalog | B | 985.86 | 81.316% | 383/471 | 0/66 | 0/11 | 0/11 | - |
| Rare catalog | C1 | 986.27 | 81.316% | 383/471 | 0/66 | 0/11 | 0/11 | - |
| Copy | A | 1033.21 | 78.882% | 254/322 | 66/66 | 11/11 | - | 11/11 |
| Copy | B | 1033.56 | 78.882% | 254/322 | 66/66 | 11/11 | - | 11/11 |
| Copy | C1 | 1029.41 | 78.882% | 254/322 | 66/66 | 11/11 | - | 11/11 |

All 44 paired input and output token hashes matched across arms. Speed divides total generated tokens by summed engine decode time. Acceptance pools draft counters. Each key counts once per reply as a complete, case-sensitive Unicode identifier anywhere, including comments. Function counts exact mentions of the requested function name. No generated commands or code were executed.

All normal coding answers reached 192 tokens. Missing names may reflect truncation. The rare catalog elicited workspace exploration and no field hits. The copy control allows 96 tokens and rotates the required array by turn. Ordered JSON strips one terminal ChatML stop marker before parsing. The harness appends a ChatML terminator even when one was already emitted, identically in all arms. These are single deterministic trials per order, with limited evidence for a speed difference. Keep A as default.

C1 neutralized 91–491 negative entries per forward coding turn and 164–378 per reverse turn. For the six original keys, a standalone tokenizer check found only the shipment fragment in shipment_ref potentially eligible outside the base tier. Its actual segmentation and FIFO membership depend on context. The experiment has little power to detect a benefit on heavily penalized identifiers.

## Coding by language, both orders pooled

| Profile | A tok/s | B tok/s | C1 tok/s | Acceptance (all) | Keys (all) |
|---|---:|---:|---:|---:|---:|
| ru | 613.71 | 613.32 | 612.64 | 57.176% | 8/12 |
| en | 784.15 | 783.83 | 783.99 | 75.526% | 12/12 |
| ar | 657.53 | 657.31 | 657.2 | 61.905% | 10/12 |
| fr | 1099.66 | 1100.29 | 1098.4 | 84.031% | 12/12 |
| hi | 853.9 | 853.71 | 853.14 | 74.811% | 11/12 |
| el | 558.63 | 558.79 | 558.71 | 50.636% | 9/12 |
| ja | 733.8 | 733.94 | 733.24 | 62.896% | 12/12 |
| he | 1220.6 | 1220.99 | 1220.21 | 87.936% | 12/12 |
| ko | 1083.22 | 1082.61 | 1082.61 | 84.085% | 12/12 |
| th | 704.85 | 704.59 | 704.72 | 57.974% | 10/12 |
| zh | 673.45 | 673.45 | 673.45 | 61.792% | 12/12 |
