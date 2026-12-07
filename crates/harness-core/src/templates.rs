use std::path::PathBuf;

use crate::model::{
    CampaignConfig, MetricDirection, MetricPattern, MetricSpec, MutationRadius, ResearchMode,
    RsiConfig, new_id, unix_now,
};

pub fn slugify(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').chars().take(48).collect()
}

pub fn default_config(
    mode: ResearchMode,
    root: PathBuf,
    name: impl Into<String>,
) -> CampaignConfig {
    let name = name.into();
    let slug = slugify(&name);
    let id = if slug.is_empty() {
        new_id("campaign")
    } else {
        slug
    };
    let (editable, immutable, run_command, metric, secondary, metric_file) = match mode {
        ResearchMode::Training => (
            vec!["train.py".to_string()],
            vec!["prepare.py".to_string(), "README.md".to_string()],
            "python3 train.py".to_string(),
            MetricSpec {
                name: "val_bpb".into(),
                regex: r"(?m)^val_bpb:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                direction: MetricDirection::Minimize,
                memory_regex: Some(r"(?m)^peak_vram_mb:\s*([0-9]+(?:\.[0-9]+)?)".into()),
            },
            vec![
                MetricPattern {
                    name: "mfu_percent".into(),
                    regex: r"(?m)^mfu_percent:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
                MetricPattern {
                    name: "total_tokens_M".into(),
                    regex: r"(?m)^total_tokens_M:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
                MetricPattern {
                    name: "num_params_M".into(),
                    regex: r"(?m)^num_params_M:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
            ],
            None,
        ),
        ResearchMode::Literature => (
            vec![
                "synthesis.md".to_string(),
                "notes".to_string(),
                "claims".to_string(),
            ],
            vec![".research-harness/evaluate.py".to_string()],
            "python3 .research-harness/evaluate.py synthesis.md".to_string(),
            MetricSpec {
                name: "quality".into(),
                regex: r"(?m)^quality:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                direction: MetricDirection::Maximize,
                memory_regex: None,
            },
            vec![
                MetricPattern {
                    name: "citation_density".into(),
                    regex: r"(?m)^citation_density:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
                MetricPattern {
                    name: "coverage".into(),
                    regex: r"(?m)^coverage:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
                MetricPattern {
                    name: "open_questions".into(),
                    regex: r"(?m)^open_questions:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
            ],
            None,
        ),
        ResearchMode::Benchmark => (
            vec!["src".to_string()],
            vec!["bench.py".to_string(), "bench.sh".to_string()],
            "./bench.sh".to_string(),
            MetricSpec {
                name: "score".into(),
                regex: r"(?m)^score:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                direction: MetricDirection::Maximize,
                memory_regex: Some(r"(?m)^peak_memory_mb:\s*([0-9]+(?:\.[0-9]+)?)".into()),
            },
            Vec::new(),
            None,
        ),
        ResearchMode::Meta => (
            vec!["program.md".to_string(), "programs".to_string()],
            vec![
                ".research-harness/meta_evaluate.py".to_string(),
                ".research-harness/ledger.json".to_string(),
            ],
            "python3 .research-harness/meta_evaluate.py".to_string(),
            MetricSpec {
                name: "research_velocity".into(),
                regex: r"(?m)^research_velocity:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                direction: MetricDirection::Maximize,
                memory_regex: None,
            },
            vec![
                MetricPattern {
                    name: "keep_rate".into(),
                    regex: r"(?m)^keep_rate:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
                MetricPattern {
                    name: "crash_rate".into(),
                    regex: r"(?m)^crash_rate:\s*([0-9]+(?:\.[0-9]+)?)".into(),
                },
            ],
            None,
        ),
    };

    CampaignConfig {
        schema_version: 1,
        id,
        name,
        mode,
        root,
        editable_files: editable,
        immutable_files: immutable,
        run_command,
        agent_command: None,
        setup_command: None,
        metric,
        secondary_metrics: secondary,
        metric_file,
        branch_prefix: "autoresearch".into(),
        time_budget_secs: match mode {
            ResearchMode::Training => 600,
            ResearchMode::Literature => 180,
            ResearchMode::Benchmark => 300,
            ResearchMode::Meta => 120,
        },
        agent_timeout_secs: 900,
        max_iterations: 100,
        auto_commit: true,
        allow_git_revert: false,
        wait_for_human_when_no_agent: true,
        rsi: RsiConfig {
            enabled: true,
            meta_every: 6,
            mutation_radius: MutationRadius::Balanced,
            max_crash_rate: 0.30,
            require_human_for_program_edits: true,
        },
        created_at: unix_now(),
    }
}

pub fn program_markdown(mode: ResearchMode, campaign_name: &str) -> String {
    let mode_specific = match mode {
        ResearchMode::Training => TRAINING_CONTRACT,
        ResearchMode::Literature => LITERATURE_CONTRACT,
        ResearchMode::Benchmark => BENCHMARK_CONTRACT,
        ResearchMode::Meta => META_CONTRACT,
    };
    format!(
        r"# Research program: {campaign_name}

You are the research agent operating inside a measurement-first autonomous research harness.
Your job is not to look busy. Your job is to produce compounding, evidence-backed research progress.

## Prime directives

1. **The evaluator is ground truth.** Never modify immutable files, tests, evaluators, datasets, or metric extraction code to make a result look better.
2. **One experiment, one hypothesis.** Make the smallest mutation that can falsify or advance the current hypothesis.
3. **Measure before optimizing.** Establish or preserve a baseline before speculative edits.
4. **Keep only measured improvement.** A change survives because the metric improves, because it dramatically simplifies at parity, or because the operator explicitly says so.
5. **Negative results are knowledge.** Record failed hypotheses crisply so the next iteration does not repeat them.
6. **Never stop at the first plateau.** If small perturbations stop working, change axes: architecture, data, optimizer, evaluation awareness, ablations, references, or synthesis structure.
7. **Protect the workspace.** Stay inside declared editable scope. Do not install dependencies, delete files, rewrite history, or broaden scope unless the operator changes the program.

## Research loop

For every iteration:

1. Read the current `program.md`, in-scope source files, recent ledger entries, and memory.
2. Write a one-sentence hypothesis with an expected directional effect.
3. Mutate only the declared editable artifact(s).
4. Commit or snapshot the mutation if the harness asks you to.
5. Run the exact evaluation command without altering it.
6. Report machine-readable metrics exactly as the evaluator emits them.
7. Decide keep/discard/crash from the metric, timeout, complexity, and reproducibility.
8. Distill the result into memory: what was learned, what evidence supports it, and what should be tried next.

## Decision policy

- `keep`: primary metric improves beyond noise, or parity is achieved with materially lower complexity/risk.
- `discard`: primary metric is flat/worse and complexity is not justified.
- `crash`: the idea cannot produce a valid measurement after at most two simple repair attempts.
- `timeout`: the run exceeds the hard budget; kill it, record it, and do not pretend it is evidence of quality.

## Complexity budget

All else equal, simpler is better. A tiny improvement bought with brittle complexity is usually a loss. Deletions that preserve parity are wins. Prefer interventions that are understandable, reversible, and composable.

## Recursive self-improvement layer

The harness meta-analyzes the experiment ledger. When it asks for program improvement:

- inspect keep/discard/crash rates, stagnation streaks, repeated failure motifs, and metric throughput;
- propose changes to the research program, hypothesis generation policy, ablation cadence, or mutation radius;
- do not weaken the evaluator or move the goalposts;
- prefer process changes that increase information gain per run, not merely more runs;
- treat the program itself as an experiment: preserve the prior version, state the expected effect, and measure subsequent research velocity.

## Output contract

When the harness invokes you, write your final machine-readable summary to the path given in the prompt as `agent_result.md` with these sections:

```markdown
## Hypothesis
## Mutation
## Files changed
## Expected effect
## Observed result
## Decision recommendation
## Memory update
## Next hypotheses
```

Do not claim that you ran a command unless you actually ran it. Quote exact metric lines when available.

{mode_specific}
"
    )
}

pub const TRAINING_CONTRACT: &str = r##"
## Training research contract

- The fixed training budget is part of the metric. Do not extend it.
- Architecture, optimizer, schedule, batch shape, model size, regularization, initialization, and implementation efficiency are valid axes.
- Validation bits-per-byte, latency, throughput, memory, or another declared primary metric is the only ranking signal.
- VRAM/memory is a soft constraint: large regressions need proportionally large quality gains.
- A NaN, OOM, compile error, or incorrect-shaped run is not a near miss unless the fix is mechanical and small.
- Prefer comparing interventions at equal wall-clock budget, sequence length, evaluation tokens, seed policy, and data order unless those are themselves the measured intervention.
- If stuck, read referenced papers/code, combine previous near misses, run ablations that isolate variables, or test a radical simplification.
"##;

pub const LITERATURE_CONTRACT: &str = r##"
## Literature research contract

- Every important claim needs evidence: citation, quote, table, artifact, or explicit uncertainty.
- Separate observations, interpretations, and speculation.
- Track contradictions directly; do not average them away.
- Prefer primary sources over reviews, and exact methods over abstracts.
- Maintain a living evidence matrix: claim, support, counterevidence, confidence, missing experiment.
- A good synthesis states what is known, what is contested, what is unknown, and what experiment would most reduce uncertainty.
- The evaluator is a heuristic gate, not truth. It checks structure, citations, coverage, contradictions, and open questions so iterations are comparable.
"##;

pub const BENCHMARK_CONTRACT: &str = r##"
## Benchmark research contract

- Treat benchmark construction as part of the research object, but never mutate the benchmark during a scored experiment unless the benchmark itself is the declared editable artifact.
- Record workload shape, seed, input distribution, hardware, compiler flags, and noise controls.
- Use fixed budgets and paired comparisons. Beware averages that hide bimodality.
- When performance improves, check correctness first. A fast wrong answer is a regression.
- Keep the fastest simple implementation over the fastest brittle implementation when differences are within noise.
"##;

pub const META_CONTRACT: &str = r##"
## Meta/RSI research contract

- The artifact under study is the research process itself: prompts, programs, experiment selection, memory writeback, evaluation cadence, and mutation radius.
- Optimize research velocity: useful validated improvements per unit time, discounted by crash rate and complexity.
- Never improve the process by weakening the metric, hiding failures, or narrowing the definition of success after the fact.
- Compare process changes over windows of experiments, not single lucky runs.
- Keep a changelog of program revisions and the evidence that motivated each revision.
"##;

pub const TRAINING_PREPARE: &str = r#"#!/usr/bin/env python3
"""Immutable deterministic data generator for the starter training campaign."""
import json
import math
import random
from pathlib import Path

def main() -> int:
    out = Path(".research-harness/training_data.json")
    out.parent.mkdir(exist_ok=True)
    rng = random.Random(1337)
    rows = []
    for i in range(1024):
        x0 = rng.uniform(-1.0, 1.0)
        x1 = rng.uniform(-1.0, 1.0)
        x2 = rng.uniform(-1.0, 1.0)
        signal = 1.7 * x0 - 1.1 * x1 + 0.45 * x2 + 0.25 * math.sin(4.0 * x0)
        y = int(signal + rng.gauss(0.0, 0.45) > 0.0)
        rows.append({"x": [x0, x1, x2], "y": y, "valid": i % 4 == 0})
    out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"dataset_rows: {len(rows)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"#;

pub const TRAINING_TRAIN: &str = r#"#!/usr/bin/env python3
"""Editable starter training program: tiny logistic regression under a fixed wall-clock budget.

Agents may change model shape, features, optimizer, schedule, regularization, or implementation.
They must not modify prepare.py, fabricate metrics, or extend the fixed token/example budget.
"""
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

DATA = Path(".research-harness/training_data.json")
if not DATA.exists():
    subprocess.run([sys.executable, "prepare.py"], check=True)
rows = json.loads(DATA.read_text())
train = [r for r in rows if not r["valid"]]
valid = [r for r in rows if r["valid"]]

# Baseline editable featurizer. Feature engineering is a valid research axis.
def features(row):
    x0, x1, x2 = row["x"]
    return [1.0, x0, x1, x2]

weights = [0.0] * len(features(train[0]))
lr = 0.22
l2 = 0.0005
rng = random.Random(7)
order = list(range(len(train)))
steps = 0
start = time.time()
# Fixed example budget: comparable interventions must respect this loop's total examples.
example_budget = 12000
while steps < example_budget:
    rng.shuffle(order)
    for row_index in order:
        if steps >= example_budget:
            break
        row = train[row_index]
        x = features(row)
        z = sum(w * v for w, v in zip(weights, x))
        p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))
        err = p - row["y"]
        for j, v in enumerate(x):
            weights[j] -= lr * (err * v + l2 * weights[j])
        steps += 1

def bits_per_byte(rows):
    loss = 0.0
    for row in rows:
        x = features(row)
        z = sum(w * v for w, v in zip(weights, x))
        p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))
        p = max(1e-9, min(1.0 - 1e-9, p))
        loss += -(row["y"] * math.log2(p) + (1 - row["y"]) * math.log2(1.0 - p))
    # Treat each label as one byte; this keeps the nanochat-style bpb contract familiar.
    return loss / max(1, len(rows)) / 8.0

accuracy = sum(int((sum(w * v for w, v in zip(weights, features(r))) > 0.0) == r["y"]) for r in valid) / len(valid)
print(f"val_bpb: {bits_per_byte(valid):.6f}")
print(f"accuracy: {accuracy:.6f}")
print(f"peak_vram_mb: {1.0 + len(weights) * 8.0 / 1_000_000.0:.6f}")
print(f"mfu_percent: {0.0:.6f}")
print(f"total_tokens_M: {example_budget / 1_000_000.0:.6f}")
print(f"num_params_M: {len(weights) / 1_000_000.0:.6f}")
print(f"train_seconds: {time.time() - start:.6f}")
"#;

pub const BENCHMARK_SH: &str = "#!/bin/sh
set -eu
python3 bench.py
";

pub const BENCHMARK_RUNNER: &str = r#"#!/usr/bin/env python3
"""Immutable benchmark runner: evaluates src/strategy.py at fixed workloads."""
import importlib.util
import statistics
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location("strategy", Path("src/strategy.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def run_case(n, trials):
    data = list(range(n, 0, -1)) + [n // 3] * (n // 10 + 1)
    times = []
    digest = 0
    for _ in range(trials):
        start = time.perf_counter()
        result = module.solve(data)
        times.append(time.perf_counter() - start)
        digest ^= hash(tuple(result[:64])) if result else 0
    return statistics.median(times), digest

# Correctness gate: a fast wrong answer is a regression, not a win.
expected_small = sorted([9, 1, 4, 4, 2])
actual_small = module.solve([9, 1, 4, 4, 2])
if actual_small != expected_small:
    print("correctness: 0")
    print("score: 0.000000")
    raise SystemExit(1)

t1, _ = run_case(800, 7)
t2, _ = run_case(3_000, 3)
expected_scaling = max(0.000001, t2 / max(t1, 0.000001))
# Median latency under fixed workloads; bonus for implementations closer to linear scaling.
latency_score = 100.0 / (1.0 + t1 * 900.0 + t2 * 80.0)
scaling_bonus = max(0.0, 18.0 - abs(expected_scaling - 12.0) * 1.5)
score = latency_score + scaling_bonus
print(f"correctness: 1")
print(f"latency_small_ms: {t1 * 1000.0:.6f}")
print(f"latency_large_ms: {t2 * 1000.0:.6f}")
print(f"scaling_ratio: {expected_scaling:.6f}")
print(f"peak_memory_mb: {8.0:.6f}")
print(f"score: {score:.6f}")
"#;

pub const BENCHMARK_STRATEGY: &str = r#"#!/usr/bin/env python3
"""Editable benchmark artifact. Replace this intentionally naive implementation."""

def solve(data):
    # Baseline bubble sort: correct but slow. The research objective is to improve score without
    # weakening correctness or changing the immutable benchmark.
    values = list(data)
    n = len(values)
    for end in range(n - 1, 0, -1):
        swapped = False
        for i in range(end):
            if values[i] > values[i + 1]:
                values[i], values[i + 1] = values[i + 1], values[i]
                swapped = True
        if not swapped:
            break
    return values
"#;

pub const LITERATURE_EVALUATOR: &str = r#"#!/usr/bin/env python3
"""Deterministic heuristic evaluator for literature synthesis artifacts.

This is intentionally simple and inspectable. Operators can replace it with a stronger immutable
rubric, but agents must not edit it during a campaign.
"""
import re
import sys
from pathlib import Path

def ratio(pattern: str, text: str) -> float:
    matches = re.findall(pattern, text, flags=re.I | re.M)
    words = max(1, len(re.findall(r"\b\w+\b", text)))
    return len(matches) / max(1.0, words / 250.0)

def main() -> int:
    if len(sys.argv) < 2:
        print("usage: evaluate.py synthesis.md", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"missing artifact: {path}", file=sys.stderr)
        return 2
    text = path.read_text(encoding="utf-8", errors="replace")
    words = len(re.findall(r"\b\w+\b", text))
    headings = len(re.findall(r"^#{1,4}\s+", text, flags=re.M))
    citations = len(re.findall(r"(\[[^\]]+\]|https?://\S+|doi:\S+|et al\.,?\s+\d{4}|\(\d{4}\))", text, flags=re.I))
    uncertainty = len(re.findall(r"\b(uncertain|unknown|contested|contradict|limitation|caveat|evidence gap)\b", text, flags=re.I))
    questions = len(re.findall(r"^[-*]?\s*(?:open question|question):|\?\s*$", text, flags=re.I | re.M))
    evidence_words = len(re.findall(r"\b(because|measured|experiment|dataset|sample|ablation|table|figure|appendix|method)\b", text, flags=re.I))

    citation_density = citations / max(1.0, words / 300.0)
    coverage = min(1.0, (headings / 8.0) * 0.45 + min(words / 1800.0, 1.0) * 0.55)
    evidence_specificity = min(1.0, evidence_words / max(1.0, words / 180.0) / 5.0)
    contradiction_awareness = min(1.0, uncertainty / 4.0)
    question_score = min(1.0, questions / 5.0)
    citation_score = min(1.0, citation_density / 4.0)

    quality = 100.0 * (
        0.30 * citation_score
        + 0.25 * coverage
        + 0.20 * evidence_specificity
        + 0.15 * contradiction_awareness
        + 0.10 * question_score
    )
    print(f"quality: {quality:.6f}")
    print(f"citation_density: {citation_density:.6f}")
    print(f"coverage: {coverage:.6f}")
    print(f"evidence_specificity: {evidence_specificity:.6f}")
    print(f"contradiction_awareness: {contradiction_awareness:.6f}")
    print(f"open_questions: {float(questions):.6f}")
    print(f"words: {float(words):.6f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"#;

pub const META_EVALUATOR: &str = r#"#!/usr/bin/env python3
"""Deterministic process evaluator for meta/RSI campaigns."""
import json
import sys
from pathlib import Path

def main() -> int:
    root = Path.cwd()
    ledger_path = root / ".research-harness" / "ledger.json"
    if not ledger_path.exists():
        print(f"missing ledger: {ledger_path}", file=sys.stderr)
        return 2
    ledger = json.loads(ledger_path.read_text())
    experiments = ledger.get("experiments", [])
    terminal = [e for e in experiments if e.get("status") in {"keep", "discard", "crash", "timeout"}]
    if not terminal:
        print("research_velocity: 0.000000")
        print("keep_rate: 0.000000")
        print("crash_rate: 0.000000")
        return 0
    keeps = sum(1 for e in terminal if e.get("status") == "keep")
    crashes = sum(1 for e in terminal if e.get("status") in {"crash", "timeout"})
    measured = [e.get("metric_value") for e in terminal if isinstance(e.get("metric_value"), (int, float))]
    improvements = 0
    direction = ledger.get("config", {}).get("metric", {}).get("direction", "maximize")
    best = None
    for value in measured:
        if best is None:
            best = value
            improvements += 1
        else:
            better = value < best if direction == "minimize" else value > best
            if better:
                best = value
                improvements += 1
    keep_rate = keeps / len(terminal)
    crash_rate = crashes / len(terminal)
    improvement_rate = improvements / len(terminal)
    velocity = max(0.0, 100.0 * (0.55 * improvement_rate + 0.35 * keep_rate - 0.45 * crash_rate))
    print(f"research_velocity: {velocity:.6f}")
    print(f"keep_rate: {keep_rate:.6f}")
    print(f"crash_rate: {crash_rate:.6f}")
    print(f"improvement_rate: {improvement_rate:.6f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"#;

pub const DEFAULT_SYNTHESIS: &str = r#"# Research synthesis

## Question

State the research question precisely.

## What is known

- Claim — evidence — confidence.

## What is contested

- Contradiction — strongest evidence on each side.

## What is unknown

- Open question: what experiment or source would resolve it?

## Evidence matrix

| Claim | Support | Counterevidence | Confidence | Next probe |
|---|---|---|---|---|

## Sources

Add exact citations, URLs, quotes, tables, or artifact references here.
"#;
