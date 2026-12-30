#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

# 1. Refuse optimization flags with literal exit code 2
rc_o=0
python3 -O "$REPO/scripts/make_manifest.py" verify >/dev/null 2>&1 || rc_o=$?
if [ "$rc_o" -ne 2 ]; then
  echo "FAIL: python3 -O did not exit 2 (got $rc_o)" >&2
  exit 1
fi
rc_env=0
PYTHONOPTIMIZE=1 python3 "$REPO/scripts/make_manifest.py" verify >/dev/null 2>&1 || rc_env=$?
if [ "$rc_env" -ne 2 ]; then
  echo "FAIL: PYTHONOPTIMIZE=1 did not exit 2 (got $rc_env)" >&2
  exit 1
fi

# 2. Compile zero-warning ISO C++17 programs into a temporary build dir (never pollutes repo)
TMPBIN="$(mktemp -d)"
trap 'rm -rf "$TMPBIN"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMPBIN/crosscheck" "$REPO/cpp/crosscheck.cpp" -lm
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMPBIN/system_a_2d" "$REPO/cpp/system_a_2d.cpp" -lm
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMPBIN/bmlj_2d_metabasin" "$REPO/cpp/bmlj_2d_metabasin.cpp" -lm
"$TMPBIN/crosscheck" > "$TMPBIN/crosscheck_cpp.json"
diff -u "$REPO/data/crosscheck_cpp.json" "$TMPBIN/crosscheck_cpp.json"

# 3. Re-run deterministic Python theorem, analysis, cross-check, and audit scripts
python3 "$REPO/scripts/prove_theorem_1.py"
python3 "$REPO/scripts/prove_theorem_2.py"
python3 "$REPO/scripts/prove_theorem_3.py"
python3 "$REPO/scripts/prove_theorem_4.py"
python3 "$REPO/scripts/analyze_bmlj.py"
python3 "$REPO/scripts/cross_check_cpp.py"
python3 "$REPO/scripts/audit_literature.py"

# 4. Run 37 adversarial tamper tests
python3 "$REPO/scripts/tamper_tests.py"

# 5. Verify SHA-256 manifest, zero .pyc files, zero leak hits
python3 "$REPO/scripts/make_manifest.py" verify

PYC_COUNT="$(find "$REPO" -name '*.pyc' -o -name '__pycache__' | wc -l)"
echo "PYC_COUNT=$PYC_COUNT"
if [ "$PYC_COUNT" -ne 0 ]; then
  echo "FAIL: found .pyc or __pycache__" >&2
  exit 1
fi

LEAK_PAT="/global/""homes/|/pscr""atch/|OPENPHYSICS-BENCH ""CANARY|answer_""keys|ghp""_|github_""pat_"
LEAK_HITS="$(grep -rnE "$LEAK_PAT" "$REPO" --exclude-dir=.git | wc -l || true)"
echo "LEAK_HITS=$LEAK_HITS"
if [ "$LEAK_HITS" -ne 0 ]; then
  echo "FAIL: found potential leak hits:" >&2
  grep -rnE "$LEAK_PAT" "$REPO" --exclude-dir=.git || true
  exit 1
fi

echo "VERIFY_OK=PASS"
