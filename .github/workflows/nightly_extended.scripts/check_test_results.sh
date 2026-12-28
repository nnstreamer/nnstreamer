#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-only
#
# Fail if a test was skipped or did not run at all: "meson test" is satisfied
# by both.
#
# Argument 1 ($1): the build directory
# Other arguments: the tests that must be among the results

set -eu

log="$1/meson-logs/testlog.json"
shift

# An empty result makes jq -e fail.
jq -es 'length > 0 and all (.result == "OK")' "$log" > /dev/null || {
  echo "::error::No test ran, or a test did not end with OK."
  jq -r 'select (.result != "OK") | "\(.name): \(.result)"' "$log"
  exit 1
}

for name in "$@"; do
  jq -r '.name' "$log" | grep -qE "(^|[ /])$name\$" || {
    echo "::error::$name did not run."
    exit 1
  }
done

echo "$(jq -r '.name' "$log" | wc -l) tests ran."
