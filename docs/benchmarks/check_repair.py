"""Recompute the repair tables from public scores, without a model or task execution.

This checks IDs, splits, attempt coverage, the selection rule and arithmetic.
For the separate diagnostic it also checks seed pairs and generation limits.
It cannot verify that the original agent outputs passed the evaluator.
"""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEARCH = ("repair-small", "ranges", "mapped")
COLUMNS = (
    "study suite candidate harness phase task attempt passed turns tokens end transport_timeouts"
).split()
PROBE_COLUMNS = (
    "seed build end passed prompt_tokens completion_tokens duplicate_text executed_tools"
).split()


def tasks():
    path = HERE.parents[1] / "examples/suites/hard.jsonl"
    ids = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("{"):
            task = json.loads(line)
            ids["hard", task["split"]].add(task["id"])
    # Reproduce the importer's sample from public task IDs alone.
    names = [f"HumanEval/{i}" for i in range(164)]
    names.sort(key=lambda name: sha256(name.encode()).digest())
    for index, name in enumerate(names[:16]):
        ids["humaneval", "test" if index % 2 else "search"].add(name.replace("/", "-"))
    return ids


def records(path, columns):
    with path.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != columns:
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row {rows.line_num}")
            yield row


def read_scores(path):
    grouped = defaultdict(dict)
    for row in records(path, COLUMNS):
        group = tuple(row[k] for k in ("study", "suite", "candidate", "harness", "phase"))
        task = row["task"]
        if task in grouped[group] or row["attempt"] != "0":
            raise ValueError(f"Unexpected attempt for {group}, {task}")
        if row["passed"] not in {"0", "1"} or row["end"] not in {
            "completed", "turn limit", "error", "cost limit"
        }:
            raise ValueError(f"Invalid outcome for {group}, {task}")
        if not 0 < int(row["turns"]) <= 10 or int(row["tokens"]) <= 0:
            raise ValueError(f"Invalid usage for {group}, {task}")
        if not row["transport_timeouts"].isdecimal():
            raise ValueError(f"Invalid retry count for {group}, {task}")
        grouped[group][task] = (
            int(row["passed"]), int(row["tokens"]), row["end"], int(row["transport_timeouts"])
        )
    return grouped


def check(path):
    scores = read_scores(path)
    ids = tasks()

    def take(study, suite, index, harness, phase):
        group = (study, suite, f"c{index:03}", harness, phase)
        rows = scores.pop(group, {})
        if not rows or set(rows) != ids[suite, phase]:
            raise ValueError(f"Missing or extra tasks for {group}")
        passed = {k for k, (ok, _, _, _) in rows.items() if ok}
        tokens = sum(count for _, count, _, _ in rows.values())
        errors = sum(end not in {"completed", "turn limit"} for _, _, end, _ in rows.values())
        lost = sum(timeouts for _, _, _, timeouts in rows.values())
        amount = f"{tokens:,}+" if lost else f"{tokens:,}"
        print(f"{study:14} {harness:13} {phase:7} {len(passed)}/{len(rows)}"
              f"  {amount:>9} tokens  {errors} errors  {lost} timeouts")
        return passed, tokens, errors

    def compare(reference, other):
        if reference[2] or other[2]:
            print("  no paired result")
            return
        wins = other[0] - reference[0]
        losses = reference[0] - other[0]
        print(f"  {len(wins)} gained, {len(losses)} lost, {len(reference[0] & other[0])} both solved")
        if wins:
            print("  gained", ", ".join(sorted(wins)))
        if losses:
            print("  lost", ", ".join(sorted(losses)))

    eligible = []
    for index, name in enumerate(SEARCH):
        passed, tokens, errors = take("linecheck", "hard", index, name, "search")
        if passed and not errors:
            eligible.append((-len(passed), tokens, index))
    if not eligible:
        raise ValueError("No eligible search candidate")
    selected = SEARCH[min(eligible)[2]]
    print("Selected", selected)
    for study, suite in (("human", "humaneval"), ("retest", "hard")):
        for phase in ("search", "test"):
            baseline = take(study, suite, 0, "guided", phase)
            compare(baseline, take(study, suite, 1, selected, phase))
            if study == "human":
                compare(baseline, take(study, suite, 2, "flow", phase))

    before = take("pair-original", "hard", 0, selected, "search")
    compare(before, take("pair-revised", "hard", 0, selected, "search"))
    if scores:
        raise ValueError(f"Unexpected groups {list(scores)}")
    print("Verified task coverage. Totals recomputed from scores.")


def check_cutoff(path):
    seeds = {"7", "42", "101", "2026"}
    arms = {"before": {}, "after": {}}
    for row in records(path, PROBE_COLUMNS):
        arm, seed = row["build"], row["seed"]
        if arm not in arms or seed not in seeds or seed in arms[arm]:
            raise ValueError(f"Unexpected pair entry {seed} {arm}")
        prompt, completion = int(row["prompt_tokens"]), int(row["completion_tokens"])
        if prompt <= 0 or not 0 < completion <= 1024:
            raise ValueError(f"Invalid token count for {seed} {arm}")
        if row["end"] not in {"completed", "turn limit", "error"}:
            raise ValueError(f"Invalid stop reason for {seed} {arm}")
        if row["passed"] not in {"0", "1"} or row["duplicate_text"] not in {"0", "1"}:
            raise ValueError(f"Invalid flag for {seed} {arm}")
        if not row["executed_tools"].isdecimal():
            raise ValueError(f"Invalid tool count for {seed} {arm}")
        arms[arm][seed] = row

    for arm, rows in arms.items():
        if set(rows) != seeds:
            raise ValueError(f"Missing seeds for {arm}")
        print(f"Cutoff probe {arm}, {len(rows)} live calls")
        for field in PROBE_COLUMNS[3:]:
            print(f"  {field:17} {sum(int(r[field]) for r in rows.values()):,}")


if __name__ == "__main__":
    check(HERE / "qwen3-4b-repair.csv")
    check_cutoff(HERE / "qwen3-4b-cutoff.csv")
