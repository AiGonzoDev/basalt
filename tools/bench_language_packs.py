"""Paired language pack runs over the native Basalt line protocol."""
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
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--only", help="comma-separated language codes")
    parser.add_argument("--code", action="store_true", help="use Python programming prompts")
    parser.add_argument("--modes", default="stock,vocab,general,coding")
    parser.add_argument("--context", type=int, default=131072)
    args = parser.parse_args()
    sys.path.insert(0, str(args.packs))
    from qwen_draft_vocab import load_inputs
    tok = load_inputs(ModelFile(args.model), [], [], need_bias=True)[-1]
    suite = json.loads((args.packs / "suite.json").read_text(encoding="utf-8"))
    suite["fr"] = ["latin", "Réponds en français.",
                   "Commence par un dialogue et écris une histoire sur un train de nuit arrêté dans une gare abandonnée.",
                   "Rédige un rapport sur les causes du retard d'un train de nuit et les mesures à prendre."]
    if args.code:
        for spec in suite.values():
            spec[2:4] = [
                "Implement Python 3.11 group_counts(rows) returning a dict of counts by 'id', ignoring missing IDs. "
                "Include three asserts and explain the edge cases in the requested language.",
                "Implement Python 3.11 merge_ranges(ranges) for inclusive integer intervals. Merge overlaps, "
                "keep disjoint intervals separate. Include three asserts and explain complexity in the requested language.",
            ]
    cmd = [args.engine, "--serve", "--model", args.model, "--kv", "int8", "--max-context", str(args.context),
           "--ple-io", "ram", "--max-running", "1", "--prompt-cache", "0", "--drafter", "dflash2", "--spec", "8"]
    env = os.environ.copy()
    env.pop("BASALT_LANGUAGE_PACKS", None)
    if args.profiles:
        env["BASALT_LANGUAGE_PACKS"] = str(args.profiles.resolve())
    if args.fixed:
        cmd.extend(["--draft-vocab", str(args.fixed)])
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

        def run(lang, mode, task, limit):
            prompt = (f"<|im_start|>user\n{suite[lang][1]} {suite[lang][task]}<|im_end|>\n"
                      "<|im_start|>assistant\n<think></think>\n\n")
            ids = tok.encode(prompt, parse_special=True)
            key = "" if mode == "stock" else f" language_profile={lang}.{mode}"
            start = time.perf_counter()
            print(f"GEN {limit} temperature=0 seed=418{key}", *ids, file=proc.stdin, flush=True)
            output = []
            for line in lines():
                if line.startswith("T "):
                    if not output:
                        first = time.perf_counter() - start
                    output.append(int(line.split()[1]))
                if line.startswith("DONE "):
                    f = line.split()
                    if not output or int(f[7]) <= 0:
                        raise RuntimeError(line)
                    return dict(lang=lang, mode=mode, task=task, code=args.code, tokens=int(f[1]), prompt=int(f[2]),
                                ms=float(f[4]), accepted=int(f[6]), offered=int(f[7]),
                                wall=time.perf_counter()-start, first=first,
                                sha=hashlib.sha256(str(output).encode()).hexdigest())

        modes = args.modes.split(",") if args.profiles else ["stock"]
        for mode in modes:
            run(args.only.split(",")[0] if args.only else "ru", mode, 2, 96)
        for i in range(args.rounds):
            for lang in (args.only.split(",") if args.only else suite):
                for mode in (modes if i % 2 == 0 else modes[::-1]):
                    print(json.dumps(run(lang, mode, 2+i % 2, args.tokens)), flush=True)
        proc.stdin.close()


if __name__ == "__main__":
    main()
