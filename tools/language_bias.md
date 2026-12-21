# Optional language preferences for Chat Completions

**Draft vocab controls the cost of guessing ahead.** A predictor proposes tokens for the main model to verify. Examples include [MTP](https://github.com/jesdga95/basalt/blob/65d4735031df982ef7f6528e328395ae94562a74/docs/models/qwen38-flash-next.md) for Qwen3.8 Flash-Next in Basalt, [DSpark](https://github.com/jesdga95/basalt/blob/65d4735031df982ef7f6528e328395ae94562a74/docs/models/deepseek41.md) for DeepSeek V4.1 Flash 1214 in Basalt, and [DFlash 2](https://github.com/jesdga95/basalt/blob/65d4735031df982ef7f6528e328395ae94562a74/docs/models/qwen4-35b-a3b.md) for Qwen4-35B-A3B in Basalt and [Strata](https://github.com/Niko1221/Strata/blob/7c98495a367b22cd968bb46f0a474058dbaf377b/docs/QWEN4_35B.md). This tool targets Qwen tokenizers only.

Scoring a very large shortlist costs more. Leaving out common word pieces causes more misses, so fewer proposals are accepted at once. Tune the shortlist for your language and workload to improve speed.

**Bias changes word choice.** A model trained heavily on English and Chinese may switch languages mid-answer. For Russian, this helper lowers scores for selected English and Chinese tokens. Russian tokens keep their scores and become relatively more likely. The coding profile spares many technical English tokens such as `return` to reduce unwanted changes to code. Check exact names and run your tests.

Pass the first file of a local Basalt pack and an explicit language. Only tokenizer sections are read and verified.

```sh
python tools/language_bias.py model.basalt --draft-vocab ru --make-bias > ru.json
python tools/language_bias.py model.basalt --draft-vocab ru --make-bias --profile coding --words ./bias_data > code.json
python tools/test_language_bias.py
```

Merge the resulting JSON object into a request to a server with the same Qwen byte BPE tokenizer and logit bias support. Without `--make-bias` the helper prints `{}`. Omit the field for normal sampling. No launch settings or draft IDs are modified. A binary shortlist contains shared tokens and cannot identify the intended language.

Supported codes are ru, ar, el, he, hi, th, ko, ja, zh, fr and en. The general profile (D) applies −0.10 to ASCII letter tokens. The coding profile (C) applies −0.30 and protects technical terms and selected subwords. Other non-target scripts receive −0.45. Han receives −3 outside Chinese, Japanese and Korean. These heuristics affect sampling and can change reasoning, identifiers and code. The English profile deliberately tests penalizing English itself.

For coding and French, pass the local [word list directory](https://github.com/AiGonzoDev/llm-language-packs/tree/v0.2.0/bias_data) with `--words`. Coding reads `technical.words`. French restricts the ASCII penalty to space-prefixed entries in `english.words`. No downloads occur. Both lists are plain ASCII words separated by whitespace.

Large maps can exceed 200,000 entries. Check request limits and latency. This helper makes no speed or quality guarantee.
