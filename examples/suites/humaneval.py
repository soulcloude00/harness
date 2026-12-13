"""Adapt a pinned OpenAI HumanEval archive for paired, tool-using runs.

The generated suite contains the upstream prompts and tests, never solutions.
Keep it outside the agent workspace. See docs/BENCHMARKS.md for the download,
license, scoring differences and the fixed sample used in this repository.
"""

import argparse
import gzip
import hashlib
import json
import shlex
from pathlib import Path

ARCHIVE_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


def task(record, split):
    name = record["entry_point"]
    stem = record["task_id"].replace("/", "-")
    starter = record["prompt"].rstrip() + "\n    raise NotImplementedError\n"
    compile(starter, "solution.py", "exec")
    # Some upstream checks call helpers defined beside the target function.
    # Run them in the solution's global namespace, as HumanEval does.
    tests = record["test"] + f"\ncheck({name})\n"
    compile(tests, "check.py", "exec")
    judge = (
        "from pathlib import Path\n"
        "scope = {'__name__': 'solution'}\n"
        "exec(compile(Path('solution.py').read_bytes(), 'solution.py', 'exec'), scope)\n"
        f"exec(compile({tests!r}, 'check.py', 'exec'), scope)\n"
    )
    compile(judge, "check.py", "exec")
    return {
        "id": stem,
        "split": split,
        "prompt": (
            f"Implement {name} in solution.py following its specification. "
            "Keep the public interface. Check your work with Python 3."
        ),
        "files": {"solution.py": starter},
        "editable_files": ["solution.py"],
        "check": "python3 -I -B -S -c " + shlex.quote(judge),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="Pinned HumanEval.jsonl.gz")
    cli.add_argument("--limit", type=int, default=164, help="First N tasks in fixed hash order")
    args = cli.parse_args()
    if not 2 <= args.limit <= 164:
        cli.error("--limit must be between 2 and 164")
    raw = args.archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        cli.error("archive checksum mismatch, use the pinned archive in docs/BENCHMARKS.md")
    records = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    # Selection and split depend only on public ids, with stable membership
    # as the sample grows. The generator never executes a candidate or a check.
    records.sort(key=lambda r: hashlib.sha256(r["task_id"].encode()).digest())
    for i, record in enumerate(records[: args.limit]):
        print(json.dumps(task(record, "test" if i % 2 else "search")))


if __name__ == "__main__":
    main()
