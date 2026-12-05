#!/usr/bin/env bash
# Local host acceptance only. No CI, download, GPU training or held-out use.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
if [[ $# -gt 1 ]]; then
  echo "usage: bash scripts/check_x369_language_ready.sh [prepared-spec.json]" >&2
  exit 2
fi
for module in \
  tests.test_train_only_development_split \
  tests.test_x369_corpus_admission \
  tests.test_x369_tinystories_shared_bank \
  tests.test_x369_geometric_p0 \
  tests.test_x369_fibre_attention \
  tests.test_x369_language_quality \
  tests.test_x369_runtime_metrics \
  tests.test_x369_language_baseline \
  tests.test_x369_gate_f
do
  printf '\n[language-ready] %s\n' "$module"
  timeout --signal=TERM --kill-after=5s 85s "$PYTHON" -m unittest -v "$module"
done
if [[ $# -eq 1 ]]; then
  printf '\n[language-ready] read-only actual input admission\n'
  timeout --signal=TERM --kill-after=5s 85s "$PYTHON" -m scripts.x369_geometric_campaign audit-inputs --spec "$1"
else
  printf '\n[language-ready] source fixtures only; actual input admission not requested\n'
fi
printf '\n[language-ready] returned checks passed; native baseline and training still required\n'
