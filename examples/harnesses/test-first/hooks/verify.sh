#!/bin/sh
# Use the same runner as the interactive tool and propagate its exit status.
exec sh "$(dirname "$0")/../tools/run_tests.sh" --verify
