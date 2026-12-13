#!/bin/sh
# Run the project's tests and print a compact result: failures and the summary only.
# The tool reports failures as text. The verify hook needs the runner's exit code.
has_python_tests() {
  for file in pyproject.toml setup.py test_*.py *_test.py tests/test_*.py tests/*_test.py; do
    if [ -f "$file" ]; then return 0; fi
  done
  return 1
}

python_tests() {
  if python3 -c 'import pytest' >/dev/null 2>&1; then
    python3 -m pytest -q
  else
    python3 -m unittest discover -q
    root_code=$?
    # Newer unittest returns 5 on empty discovery. A second suite can still
    # supply the tests, but a genuine failure in either suite must propagate.
    case "$root_code" in 0|5) ;; *) return "$root_code" ;; esac
    # unittest skips directories without __init__.py on some Python versions.
    if [ -d tests ] && [ ! -f tests/__init__.py ]; then
      python3 -m unittest discover -s tests -q
      nested_code=$?
      if [ "$nested_code" -ne 5 ]; then return "$nested_code"; fi
    fi
    return "$root_code"
  fi
}

if [ -f Cargo.toml ]; then
  out=$(cargo test --quiet 2>&1); code=$?
elif [ -f package.json ] && grep -q '"test"' package.json; then
  out=$(npm test --silent 2>&1); code=$?
elif has_python_tests; then
  out=$(python_tests 2>&1); code=$?
elif [ -f go.mod ]; then
  out=$(go test ./... 2>&1); code=$?
else
  echo "no test runner detected (looked for Cargo.toml, package.json, Python tests, go.mod)"
  exit 0
fi
if [ "${1:-}" = "--verify" ]; then
  printf '%s\n' "$out" | tail -30
  exit "$code"
fi
# Keep what matters: failure lines and the tail, not thousands of passing-test logs.
printf '%s\n' "$out" | grep -E 'FAIL|Error|error|assert|Traceback|panicked|^E ' | head -40
printf -- '--- last lines ---\n'
printf '%s\n' "$out" | tail -15
printf 'exit status: %s\n' "$code"
