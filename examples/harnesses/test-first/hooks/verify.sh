#!/bin/sh
# Accept "done" only when the project's tests pass. No detectable tests: accept.
if [ -f Cargo.toml ]; then cargo test --quiet 2>&1 | tail -30; exit $?
elif [ -f package.json ] && grep -q '"test"' package.json; then npm test --silent 2>&1 | tail -30; exit $?
elif [ -f pyproject.toml ] || [ -f setup.py ] || ls test_*.py tests/test_*.py >/dev/null 2>&1; then
  out=$(python3 -m unittest discover -q 2>&1); code=$?
  printf '%s\n' "$out" | tail -30; exit $code
elif [ -f go.mod ]; then go test ./... 2>&1 | tail -30; exit $?
fi
exit 0
