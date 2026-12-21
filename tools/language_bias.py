"""Generate optional language preferences for one Chat Completions request."""
import argparse
import json
from pathlib import Path

import regex

from model_file import ModelFile
from tokenizer import Tokenizer


def load(source, language):
    lang = resolve(language)
    model = ModelFile(str(source))

    def read(name):
        key = "tokenizer/" + name
        if key not in model.names() or not model.verify(key):
            raise ValueError(f"missing or damaged {key}")
        return model.read(key)

    return tokenizer_from(read), lang


SCRIPTS = {
    "ru": ("Cyrillic",), "ar": ("Arabic",), "el": ("Greek",), "he": ("Hebrew",),
    "hi": ("Devanagari",), "th": ("Thai",), "ko": ("Hangul", "Han"),
    "ja": ("Hiragana", "Katakana", "Han"), "zh": ("Han",),
    "fr": ("Latin",), "en": ("Latin",),
}
ALIASES = dict(zip("cyrillic arabic greek hebrew devanagari thai hangul japanese han".split(),
                   "ru ar el he hi th ko ja zh".split()))
NAMES = sorted(set().union(*SCRIPTS.values()))
SCRIPT = {s: regex.compile(r"(?V1)[\p{scx=" + s + "}]+") for s in NAMES}
KNOWN = regex.compile("|".join(r"\p{sc=" + s + "}" for s in NAMES))
WORD = regex.compile(r"[\p{L}\p{M}]+")


def resolve(name):
    if isinstance(name, str):
        lang = ALIASES.get(name, name)
        if lang in SCRIPTS:
            return lang
    raise ValueError("choose a named --draft-vocab language, not a binary filename")


def tokenizer_from(read):
    cfg = json.loads(read("tokenizer.json"))
    if cfg["model"] != "gpt2" or cfg["pre"] not in ("qwen35", "qwen4"):
        raise ValueError("expected Qwen byte BPE")
    vocab = json.loads(read("vocab.json"))
    types = json.loads(read("token_type.json"))
    size = len(vocab)
    if not size or cfg["vocab_size"] != size or len(types) != size or set(vocab.values()) != set(range(size)):
        raise ValueError("inconsistent vocabulary or token types")
    merges = read("merges.txt").decode("utf-8").splitlines()
    return Tokenizer(sorted(vocab, key=vocab.get), merges, types, cfg["pre"], cfg.get("special_ids"))


def read_words(folder, name):
    if folder is None:
        raise ValueError(f"--words must point to a directory containing {name}")
    terms = set((folder / name).read_text(encoding="ascii").split())
    if not terms or not all(w.isalpha() for w in terms):
        raise ValueError(f"expected ASCII words in {name}")
    return terms


def make_bias(tok, lang, profile, folder):
    keep = SCRIPTS[lang]
    french_filter = read_words(folder, "english.words") if lang == "fr" else None
    coding = profile == "coding"
    terms = read_words(folder, "technical.words") if coding else set()
    protected = set()
    for term in terms:
        for form in (term, term.title(), term.upper()):
            for prefix in ("", " ", "_", "."):
                protected.update(tok.encode(prefix + form))
    special = set(tok.special_ids.values())
    result = {}
    for i, kind in enumerate(tok.token_types):
        if kind != 1 or i in special:
            continue
        raw = tok.decode([i])
        word = raw.strip()
        if not WORD.fullmatch(word) or not any(c.isalpha() for c in word):
            continue
        if word.isascii():
            if french_filter is not None and (raw != " " + word or word not in french_filter):
                continue
            if word.lower() in terms or (len(word) >= 3 and i in protected):
                continue
            result[i] = -0.30 if coding else -0.10
            continue
        scripts = {s for s, pattern in SCRIPT.items() if pattern.fullmatch(word)}
        if not scripts and KNOWN.search(word):
            continue  # mixed scripts
        if scripts.isdisjoint(keep):
            result[i] = -3.0 if "Han" in scripts else -0.45
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="first file of the local .basalt pack")
    parser.add_argument("--make-bias", action="store_true", help="emit request fields instead of {}")
    parser.add_argument("--draft-vocab", choices=[*SCRIPTS, *ALIASES])
    parser.add_argument("--profile", choices=["general", "coding"], default="general")
    parser.add_argument("--words", type=Path, help="language pack word list directory for coding or French")
    args = parser.parse_args()
    if not args.make_bias:
        print("{}")
        return
    try:
        tok, lang = load(args.source, args.draft_vocab)
        bias = make_bias(tok, lang, args.profile, args.words)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"logit_bias": bias}, separators=(",", ":")))


if __name__ == "__main__":
    main()
