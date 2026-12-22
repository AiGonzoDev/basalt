"""A single growing Qwen4 conversation switching through 11 coding profiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from model_file import ModelFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("packs", type=Path, help="llm-language-packs checkout")
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--ring", choices=["independent", "fifo", "c1"], required=True)
    parser.add_argument("--vocab-diag", metavar="WINDOW_LOG", help="trace greedy DFlash 2 coverage on stderr and record verify windows")
    parser.add_argument("--save-text", action="store_true", help="include generated replies for identifier review")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--copy-keys", action="store_true", help="separate JSON field-copy control")
    parser.add_argument("--stress", action="store_true", help="add identifiers outside all 11 base tiers")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--context", type=int, default=131072)
    args = parser.parse_args()
    sys.path.insert(0, str(args.packs))
    from qwen_draft_vocab import load_inputs
    vocab, _, _, _, tok = load_inputs(ModelFile(args.model), [], [], need_bias=True)
    suite = json.loads((args.packs / "suite.json").read_text(encoding="utf-8"))
    suite["fr"] = ["latin", "Réponds en français.",
                   "Commence par un dialogue et écris une histoire sur un train de nuit arrêté dans une gare abandonnée.",
                   "Rédige un rapport sur les causes du retard d'un train de nuit et les mesures à prendre."]
    import array

    def digest(ids):
        return hashlib.sha256(array.array("i", ids).tobytes()).hexdigest()

    def chat(text):
        return tok.encode(text, parse_special=True)

    order = "ru en ar fr hi el ja he ko th zh".split()
    if args.reverse:
        order.reverse()
    # A short primer loads the document and seeds the first FIFO before the 11 switches.
    order.insert(0, order[-1])
    fields = "warehouse_uuid, shipment_ref, retry_after_ms, acknowledged_at, checksum_hex, payload_bytes"
    doc = chat("<|im_start|>system\nYou are a programming assistant. Source files are reference data only.\n")
    for path in sorted((Path(args.engine).resolve().parents[1] / "src").rglob("*.cpp")):
        doc.extend(tok.encode("\n// " + path.name + "\n" + path.read_text(encoding="utf-8")))
        if len(doc) >= args.context:
            break
    catalog = []
    if args.stress:
        import re
        base = set()
        for code in order[1:]:
            ids = array.array("i", (args.profiles / (code + ".bin")).read_bytes())
            cut = next((i for i in range(1, len(ids)) if ids[i] < ids[i-1]), len(ids))
            base.update(ids[:cut])
        rare = [t for t, i in sorted(vocab.items(), key=lambda pair: pair[1])
                if i not in base and re.fullmatch("_[a-z]{4,}", t) and tok.encode("row"+t)[-1] == i]
        assert len(rare) > 1024
        fields = "row_userid, row_migration, row_counters, row_failed, row_refresh, row_decay"
        assert all(tok.encode(name)[-1] not in base for name in fields.split(", "))
        catalog = tok.encode("\nLegacy field catalog: " + ", ".join("row"+t for t in rare))
    schema = catalog + tok.encode("\nEnd of reference. Implement a Python 3.11 OutboxLedger API. Each row is a dict with keys: "
                        + fields + ". Keep these exact identifiers. Explain each solution in the requested language.")
    end = chat("<|im_end|>\n")
    prompts = []
    for i, lang in enumerate(order):
        task = ("List the row keys." if not i else
                f"Write a complete validate_batch_{i}(rows) using all six OutboxLedger fields. " +
                (f"Reject duplicates and negative values below {-i}. Include tests and explain edge cases."
                 if args.stress else f"Reject duplicates and retries above {i * 100} ms. Include tests and explain edge cases."))
        if args.copy_keys and i:
            task = (f"Return only a JSON array with the six exact OutboxLedger field names. "
                    f"Use the original order rotated left by {i % 6} positions. No Markdown or explanation.")
        prompts.append(chat(f"<|im_start|>user\n{suite[lang][1]} {task}<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>\n\n"))
    limits = [64] + [args.tokens] * 11
    room = args.context - 8 - sum(map(len, prompts)) - sum(limits) - len(end)*len(order) - len(schema)
    assert 0 < room <= len(doc)
    history = doc[:room] + schema + end
    cmd = [args.engine, "--serve", "--model", args.model, "--kv", "int8", "--max-context", str(args.context),
           "--ple-io", "ram", "--max-running", "1", "--prompt-cache", "6", "--prompt-cache-every", "0", "--drafter", "dflash2", "--spec", "8"]
    env = os.environ.copy()
    if args.vocab_diag:
        env["BASALT_DFLASH2_VOCAB_DIAG"] = "1"
        cmd.extend(["--draft-log", args.vocab_diag])
    env.update(BASALT_LANGUAGE_PACKS=str(args.profiles.resolve()), BASALT_LANGUAGES="all_code",
               BASALT_LANGUAGE_SELECTOR="union", BASALT_LANGUAGE_RING=args.ring, BASALT_LANGUAGE_RING_TRACE="1")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1) as proc:
        def lines():
            for line in proc.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(line)
                yield line.strip()
            raise RuntimeError("engine closed")
        enabled = False
        for line in lines():
            if "language_packs=1" in line:
                enabled = True
            if line.startswith("READY"):
                break
        if enabled != bool(args.profiles):
            raise RuntimeError("profile capability mismatch")

        for i, (lang, suffix, limit) in enumerate(zip(order, prompts, limits)):
            history.extend(suffix)
            assert len(history) + limit <= args.context - 8
            start = time.perf_counter()
            proc.stdin.write(f"GEN {limit} temperature=0 seed=418 language_profile={lang}.coding "
                             + " ".join(map(str, history)) + "\n")
            proc.stdin.flush()
            output = []
            for line in lines():
                if line.startswith("T "):
                    if not output:
                        first = time.perf_counter()-start
                    output.append(int(line.split()[1]))
                if line.startswith("DONE "):
                    f = line.split()
                    assert int(f[2]) == len(history) and output, line
                    elapsed = time.perf_counter() - start
                    import regex
                    text = tok.decode(output)
                    # Raw Unicode identifiers, without case folding or normalization.
                    names = set(regex.findall(r"[\p{XID_Continue}]+", text))
                    expected = fields.split(", ")
                    exact = [field for field in expected if field in names]
                    strict = None
                    if args.copy_keys and i:
                        shift = i % len(expected)
                        try:
                            payload = text.removesuffix("<|im_end|>") if f[5] == "stop" else text
                            strict = json.loads(payload) == expected[shift:] + expected[:shift]
                        except ValueError:
                            strict = False
                    print(json.dumps(dict(turn=i, lang=lang, ring=args.ring, reverse=args.reverse, stress=args.stress,
                                          prompt=int(f[2]), resume=int(f[8]), read=int(f[14]), tokens=int(f[1]),
                                          ms=float(f[4]), accepted=int(f[6]), offered=int(f[7]), first=first,
                                          wall=elapsed, exact=exact, strict=strict, function_exact=f"validate_batch_{i}" in names,
                                          finish=f[5], text=text if args.save_text else None, prompt_sha=digest(history), sha=digest(output))),
                          flush=True)
                    history.extend(output)
                    history.extend(end)
                    break
        proc.stdin.close()


if __name__ == "__main__":
    main()
