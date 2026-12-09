#!/bin/sh
# Run the project's tests and print a compact result: failures and the summary only.
# Always exits 0: the output is the tool result; the verify hook decides pass/fail.
if [ -f Cargo.toml ]; then
  out=$(cargo test --quiet 2>&1); code=$?
elif [ -f package.json ] && grep -q '"test"' package.json; then
  out=$(npm test --silent 2>&1); code=$?
elif [ -f pyproject.toml ] || [ -f setup.py ] || ls test_*.py tests/test_*.py >/dev/null 2>&1; then
  if python3 -c 'import pytest' >/dev/null 2>&1; then
    out=$(python3 -m pytest -q 2>&1); code=$?
  else
    out=$(python3 -m unittest discover -q 2>&1); code=$?
  fi
elif [ -f go.mod ]; then
  out=$(go test ./... 2>&1); code=$?
else
  echo "no test runner detected (looked for Cargo.toml, package.json, Python tests, go.mod)"
  exit 0
fi
# Keep what matters: failure lines and the tail, not thousands of passing-test logs.
printf '%s\n' "$out" | grep -E 'FAIL|Error|error|assert|Traceback|panicked|^E ' | head -40
printf -- '--- last lines ---\n'
printf '%s\n' "$out" | tail -15
printf 'exit status: %s\n' "$code"
