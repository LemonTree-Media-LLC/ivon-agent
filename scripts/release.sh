#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  --check-native)
    [[ $# == 1 && "$(uname -s)" == Darwin ]] || {
      echo "Run --check-native on macOS with the packaged sandbox installed" >&2; exit 2; }
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    IVON_TEST_NATIVE_ROOT="$scratch" python3 -m unittest tests.test_ivon_cli tests.test_native_ivon \
      tests.test_ivon_display tests.test_ivon_models tests.test_ivon_resume tests.test_ivon_account
    ;;
  *) exec python3 scripts/release.py "$@" ;;
esac
