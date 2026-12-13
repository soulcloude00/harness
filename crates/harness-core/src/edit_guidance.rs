//! Per-task coaching for tool-using repair models. These are hints, never verification
//! results. We neither run commands nor inspect files, prompts or evaluator checks.

use crate::sandbox::{command_status, no_tests_ran};
use crate::tools::{Permission, ToolCall, ToolRegistry};

#[derive(Default)]
enum Progress {
    #[default]
    Start,
    Exploring,
    Read,
    Saved,
    FailedCheck,
    EmptySuite,
    Checked,
    Blocked,
}

#[derive(Default)]
pub(crate) struct EditGuidance {
    progress: Progress,
    python: bool,
    previous_check: Option<String>,
}

impl EditGuidance {
    pub(crate) const REQUIRED: [&'static str; 3] = ["read_file", "write_file", "shell"];

    /// Do not encourage unavailable tools, including on read-only and shell-free runs.
    pub(crate) fn enabled(tools: &ToolRegistry) -> Option<Self> {
        Self::REQUIRED
            .iter()
            .all(|name| tools.decide(name) != Permission::Deny)
            .then(Self::default)
    }

    /// Don't ask a model to repeat a rejected action or work around policy.
    pub(crate) fn blocked(&mut self, tool: &str) {
        if matches!(tool, "write_file" | "edit_file" | "replace_lines" | "shell") {
            self.progress = Progress::Blocked;
        }
    }

    /// Observe only executed calls, before output hooks, clipping and meter lines.
    pub(crate) fn observe(&mut self, call: &ToolCall, ok: bool, output: &str) -> Option<String> {
        if !ok || matches!(self.progress, Progress::Blocked) {
            return None;
        }
        // An unavailable dependency can derail a whole turn budget before
        // the first edit. Don't remember setup failures as a check to rerun.
        if call.name == "shell"
            && command_status("shell", output).is_some_and(|status| status != "0")
            && dependency_error(output)
        {
            self.progress = match self.progress {
                Progress::Start | Progress::Exploring => Progress::Exploring,
                Progress::Read => Progress::Read,
                _ => Progress::FailedCheck,
            };
            return Some("Check the project's local environment and import paths. For offline work use a standard library or an installed alternative. Avoid repeated installs. If a required dependency is unavailable, report the blocker.".into());
        }
        match call.name.as_str() {
            "grep" | "glob" | "list_dir" | "shell"
                if matches!(
                    self.progress,
                    Progress::Start | Progress::Exploring | Progress::Read
                ) =>
            {
                if matches!(self.progress, Progress::Start) {
                    self.progress = Progress::Exploring;
                }
                if call.name == "shell"
                    && let Some(command) = call.arguments["command"].as_str()
                    && (looks_like_check(command)
                        || command_status(&call.name, output).is_some_and(|status| status != "0"))
                    && !no_tests_ran(output)
                    && command.len() <= 4096
                {
                    self.previous_check = Some(command.to_string());
                }
                if call.name == "grep" && !output.starts_with("no matches") {
                    return Some("Use read_file with offset near the matching line and a short limit to inspect the surrounding code before editing.".into());
                }
                None
            }
            "read_file" if matches!(self.progress, Progress::Start | Progress::Exploring) => {
                self.progress = Progress::Read;
                if output.contains("pass offset/limit to read more]") {
                    return Some("Partial read. Search for the relevant lines and make a targeted edit. For large data files process the whole file with a script.".into());
                }
                Some("For a requested fix, follow the specification. Make a targeted edit or use write_file for a complete replacement. Code in chat will not be saved.".into())
            }
            "write_file" | "edit_file" | "replace_lines" => {
                if call.name == "write_file"
                    && output.ends_with("The file was already identical. No contents changed.")
                {
                    return None;
                }
                self.progress = Progress::Saved;
                self.python = call.arguments["path"]
                    .as_str()
                    .is_some_and(|path| path.ends_with(".py"));
                if self.previous_check.is_some() {
                    Some("Use shell to rerun the earlier check against this save. Follow the first failure back to the source.".into())
                } else if self.python {
                    Some(PYTHON_CHECK.into())
                } else {
                    Some("Use shell to check this save. Assert exact expected outputs for a boundary case that would fail with the original code. Run the available tests.".into())
                }
            }
            "shell" => {
                let command = call.arguments["command"].as_str().unwrap_or_default();
                if no_tests_ran(output) {
                    self.progress = Progress::EmptySuite;
                    return Some(if self.python {
                        "No tests ran. Stop test discovery. Import the changed function in a python3 heredoc and assert exact results for two concrete inputs."
                    } else {
                        "No tests ran. Stop repeating discovery. Run a direct regression check with expected outputs."
                    }.into());
                }
                let status = command_status(&call.name, output);
                if status.is_some_and(|code| code != "0") {
                    self.progress = Progress::FailedCheck;
                    if self.python && output.contains("AssertionError") {
                        let detail = failed_assertion(command, output)
                            .map(|line| format!(" at {line}"))
                            .unwrap_or_default();
                        return Some(format!(
                            "An assertion failed{detail}. Inspect the actual value and derive the expected value from the request again. Correct the implementation or the test setup before rerunning. Do not weaken the requirements."
                        ));
                    }
                    return Some(if self.python && (output.contains("SyntaxError") || output.contains("IndentationError")) {
                        "Locate the syntax error in the traceback. For a saved file check indentation, duplicate definitions and literal backslash escapes. For inline Python use a quoted heredoc."
                    } else {
                        "The command failed. Use the first error to correct the implementation or invocation before trying again."
                    }.into());
                }
                if command_status(&call.name, output) == Some("0")
                    && (looks_like_check(command)
                        || self.previous_check.as_deref() == Some(command))
                {
                    self.progress = Progress::Checked;
                } else if !matches!(self.progress, Progress::Checked) && command.contains("print(")
                {
                    return Some("Compare these values to expected results derived independently from the request. Replace prints with assertions and fix discrepancies.".into());
                }
                None
            }
            _ => None,
        }
    }

    /// At most once per task. Lack of evidence cannot justify claiming failure or success.
    pub(crate) fn reminder(&self) -> Option<&'static str> {
        match self.progress {
            Progress::Exploring | Progress::Read => Some(
                "[harness] No file edit was recorded. If the user requested a change and it is allowed, locate the source, apply a minimal fix with tools and check it. Otherwise answer directly or report the blocker.",
            ),
            Progress::Saved => Some(
                "[harness] I did not see a test after your last edit. Run a focused check with shell now. Derive exact expected values from the requirements and assert them on boundary cases. Fix any failure and rerun.",
            ),
            Progress::FailedCheck => Some(
                "[harness] A command failed after your edit. Investigate the failure, fix it if possible and rerun the relevant checks. Report any remaining failure.",
            ),
            Progress::EmptySuite => Some(
                "[harness] The runner found zero tests. Try a direct assertion on a boundary case instead of discovery, or explain why verification is blocked.",
            ),
            Progress::Start | Progress::Checked | Progress::Blocked => None,
        }
    }
}

const PYTHON_CHECK: &str = "Use shell now for two short assertions that would fail with the original code. Derive exact expected outputs independently. Replace the placeholders in this command pattern.\npython3 - <<'PY'\nfrom module import function\nassert function(inputs) == expected\nPY";

/// Recognize diagnostics rather than parsing or repeating a shell command.
/// No package names or arbitrary lines from stderr are echoed into guidance.
fn dependency_error(output: &str) -> bool {
    output.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("ModuleNotFoundError: No module named ")
            || line.starts_with("Error: Cannot find module ")
            || line.starts_with("Error [ERR_MODULE_NOT_FOUND]:")
            || line.starts_with("error: externally-managed-environment")
            || line.starts_with("ERROR: No matching distribution found for ")
            || line.starts_with("ERROR: Could not find a version that satisfies the requirement ")
    })
}

/// Python's stdin traceback names the failing line but omits its source. Recover
/// only an unambiguous assertion in a simple heredoc. Never evaluate any shell text.
fn failed_assertion(command: &str, output: &str) -> Option<String> {
    let (head, source) = command.trim_start().split_once('\n')?;
    let (run, delimiter) = head.split_once("<<")?;
    let mut words = run.split_whitespace();
    if !matches!(words.next(), Some("python" | "python3"))
        || !words.all(|arg| matches!(arg, "-" | "-B" | "-I" | "-S"))
    {
        return None;
    }
    let marker = delimiter.trim().trim_matches(['\'', '"']);
    if marker.is_empty()
        || !marker
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || source.lines().next_back()? != marker
        || source.lines().filter(|line| *line == marker).count() != 1
    {
        return None;
    }
    let n = output.lines().rev().find_map(|line| {
        line.trim()
            .strip_prefix("File \"<stdin>\", line ")?
            .split(',')
            .next()?
            .parse::<usize>()
            .ok()
    })?;
    let line = source
        .lines()
        .take_while(|line| *line != marker)
        .nth(n.checked_sub(1)?)?
        .trim();
    line.starts_with("assert ").then(|| {
        let sample: String = line.chars().take(180).collect();
        format!("line {n} ({sample:?})")
    })
}

/// This heuristic only controls whether to spend a turn asking for stronger evidence.
/// An exit code alone (e.g. from `cat` or printing a result) is weak evidence.
fn looks_like_check(command: &str) -> bool {
    if matches!(
        command.split_whitespace().next(),
        Some("ls" | "cat" | "echo" | "printf" | "grep" | "rg" | "head" | "tail" | "find")
    ) {
        return false;
    }
    command
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|word| {
            matches!(
                word,
                "test"
                    | "tests"
                    | "pytest"
                    | "unittest"
                    | "assert"
                    | "check"
                    | "jest"
                    | "vitest"
                    | "rspec"
                    | "ctest"
            ) || word.starts_with("assert_")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(name: &str, command: &str) -> ToolCall {
        ToolCall {
            id: "one".into(),
            name: name.into(),
            arguments: json!({"path":"src/main.py","command":command}),
        }
    }

    #[test]
    fn a_check_is_about_the_last_content_change_and_a_real_command() {
        let mut feedback = EditGuidance::default();
        let write = request("write_file", "");
        let test = request("shell", "python3 -c 'assert 1 + 1 == 2'");
        feedback.observe(&test, true, "exit: 0");
        assert!(
            feedback
                .observe(&write, true, "saved")
                .unwrap()
                .contains("rerun")
        );
        for command in [
            "cat tests/test_main.py",
            "ls tests",
            "echo assert",
            "python3 -c 'print(2)'",
        ] {
            feedback.observe(&request("shell", command), true, "exit: 0");
            assert!(feedback.reminder().unwrap().contains("last edit"));
        }
        feedback.observe(&test, true, "exit: 1\nAssertionError");
        assert!(feedback.reminder().unwrap().contains("failed"));
        feedback.observe(&test, false, "not run");
        assert!(feedback.reminder().is_some());
        feedback.observe(&test, true, "exit: 0");
        assert!(feedback.reminder().is_none());
        feedback.observe(
            &write,
            true,
            "The file was already identical. No contents changed.",
        );
        assert!(feedback.reminder().is_none());
        feedback.observe(&request("edit_file", ""), true, "edited");
        assert!(feedback.reminder().is_some());
    }

    #[test]
    fn maps_a_python_stdin_failure_to_its_own_assertion_without_running_it() {
        let mut feedback = EditGuidance::default();
        feedback.observe(&request("write_file", ""), true, "saved");
        let code = "python3 - <<'PY'\nfrom api import add\n\nassert add(3, 4) == 8\nPY";
        let output = "exit: 1\nstderr:\n  File \"<stdin>\", line 3, in <module>\nAssertionError";
        let hint = feedback
            .observe(&request("shell", code), true, output)
            .unwrap();
        assert!(hint.contains("assert add(3, 4) == 8"));
        assert!(!hint.contains("from api"));
        assert!(failed_assertion("cat <<EOF\nsecret\nEOF", output).is_none());
        assert!(failed_assertion(code, &output.replace("line 3", "line 0")).is_none());
        assert!(failed_assertion(code, &output.replace("line 3", "line 300")).is_none());
        assert!(failed_assertion(code, &output.replace("<stdin>", "api.py")).is_none());
        assert!(failed_assertion(&format!("{code}\n{code}"), output).is_none());
    }

    #[test]
    fn a_missing_dependency_is_not_a_check_to_repeat_after_a_save() {
        let mut feedback = EditGuidance::default();
        let run = request("shell", "python3 task.py");
        let stderr = "stderr:\nModuleNotFoundError: No module named 'unavailable'";
        assert!(
            feedback
                .observe(&run, true, &format!("exit: 0\n{stderr}"))
                .is_none()
        );
        let hint = feedback
            .observe(&run, true, &format!("exit: 1\n{stderr}"))
            .unwrap();
        assert!(hint.contains("standard library") && !hint.contains("'unavailable'"));
        let after = feedback
            .observe(&request("write_file", ""), true, "saved")
            .unwrap();
        assert!(!after.contains("earlier check"));
        let install = request("shell", "python3 -m pip install unavailable");
        let error = "exit: 1\nstderr:\nERROR: No matching distribution found for unavailable";
        assert!(
            feedback
                .observe(&install, true, error)
                .unwrap()
                .contains("repeated installs")
        );
        assert!(feedback.reminder().unwrap().contains("failed"));
        feedback.blocked("shell");
        assert!(feedback.observe(&install, true, error).is_none());
    }

    #[test]
    fn empty_discovery_gets_actionable_feedback_even_on_exit_zero() {
        let mut feedback = EditGuidance::default();
        feedback.observe(&request("write_file", ""), true, "saved");
        let discover = request("shell", "python3 -m unittest discover");
        let hint = feedback
            .observe(&discover, true, "exit: 0\nRan 0 tests in 0.001s")
            .unwrap();
        assert!(hint.contains("No tests ran"));
        assert!(feedback.reminder().unwrap().contains("zero tests"));
        feedback.observe(&discover, true, "exit: 0\nRan 12 tests in 0.001s\nOK");
        assert!(feedback.reminder().is_none());
    }
}
