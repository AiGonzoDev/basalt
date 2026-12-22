"""Summarize paired bench_language_ring JSONL and DF2VOC stderr logs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def windows(log):
    block = []
    for line in log.splitlines():
        if "DF2VOC " in line:
            m = re.search(r"DF2VOC pos=(\d+) offered=(\d+) accepted=(\d+) path=([BRO]+)$", line)
            if not m:
                raise ValueError(f"invalid diagnostic line: {line}")
            pos, offered, accepted = map(int, m.groups()[:3])
            path = m[4]
            if not (0 <= accepted <= offered and len(path) == accepted + (accepted < offered)
                    and "O" not in path[:accepted]):
                raise ValueError("inconsistent path or accepted token outside the scored rows")
            block.append((pos, offered, accepted, path))
        if "basalt serve: prompt " in line and "generated in" in line:
            yield block
            block = []
    if block:
        raise ValueError("unfinished request")


def summarize(stems):
    counts = defaultdict(Counter)
    depths = defaultdict(Counter)
    for stem in stems:
        turns = [json.loads(line) for line in Path(stem + ".jsonl").read_text().splitlines()]
        blocks = list(windows(Path(stem + ".log").read_text(encoding="utf-8")))
        if len(blocks) != len(turns) or not any(blocks):
            raise ValueError("expected one serve summary per turn and DF2VOC records")
        # --draft-log also includes suffix lookup proposals. These do not use
        # the neural head and must never be scored as vocabulary rejections.
        fname = Path(stem + ".windows")
        if fname.exists():
            groups = []
            for line in fname.read_text().splitlines():
                if line.startswith("R "):
                    groups.append([])
                    first = True
                if line.startswith("W "):
                    if first:  # folded prompt, no proposal
                        first = False
                        continue
                    n, a, lookup = map(int, line.split()[1:4])
                    if n > 1 and not lookup:
                        groups[-1].append((n-1, a))
            observed = [[(n, a) for _, n, a, _ in b] for b in blocks]
            if groups != observed:
                raise ValueError("neural window sequence differs from --draft-log")
        for t, block in zip(turns, blocks):
            if not t["turn"]:
                continue
            c = counts[t["lang"]]
            c.update(tokens=t["tokens"], ms=t["ms"], offered=t["offered"], accepted=t["accepted"])
            for pos, n, a, path in block:
                if not t["prompt"] - 1 <= pos < t["prompt"] + t["tokens"]:
                    raise ValueError("wrong request position")
                c.update(neural=n, kept=a, tail=n-len(path))
                for i, tier in enumerate(path):
                    depths[i+1]["checked"] += 1
                    if i < a:
                        c["hit_" + tier] += 1
                        depths[i+1]["accepted"] += 1
                    else:
                        c[tier] += 1
                        depths[i+1][tier] += 1
    for c in counts.values():
        misses = c["B"] + c["R"] + c["O"]
        c["misses"] = misses
        c["other_offered"] = c["offered"] - c["neural"]
        c["other_accepted"] = c["accepted"] - c["kept"]
        if not 0 <= c["other_accepted"] <= c["other_offered"]:
            raise ValueError("inconsistent neural and total counters")
    counts["total"] = sum(counts.values(), Counter())
    for c in counts.values():
        c["oov_miss_pct"] = 100 * c["O"] / c["misses"] if c["misses"] else None
    return dict(counts), dict(depths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stems", nargs="+", help="paths without .log or .jsonl")
    args = parser.parse_args()
    rows, depths = summarize(args.stems)
    print(json.dumps(dict(profiles=rows, positions=depths), indent=2))
