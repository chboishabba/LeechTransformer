#!/usr/bin/env bash
# Original Gate F B64/T16/parallel2; no automatic retry or driver deployment.
set -euo pipefail
cd "$(dirname "$0")/.."
phase="${1:-host}"
case "$phase" in host|run|continue|run-new-boot|requalify-continue) ;; *) echo "usage: $0 host|run|continue|run-new-boot|requalify-continue" >&2; exit 2;; esac
: "${GFX803_ROOT:?Set GFX803_ROOT to the gfx803_compat_graph checkout}"
PYTHON="${PYTHON:-python}"
CORE_ROOT="${CORE_ROOT:-/home/c/Documents/code/dashiCORE_6a47eb1b}"
CORE_HEAD=6a47eb1bcc435c32c80fe679d87c6b0b33d3def5
GFX_HEAD=0d320de39ff19073bfd14c0de2fe3bf878b74c3d
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/mnt/truenas/comet-net/experiments/x369_native_translation_20261126}"
SPEC="${SPEC:-$EXPERIMENT_ROOT/tinystories_4096_20261204/common_spec.json}"
HEAD="$(git rev-parse HEAD)"
OUT="${OUT:-$EXPERIMENT_ROOT/gate_f_spv_b64_${HEAD:0:8}_cold}"
CAPTURE_ROOT="${CAPTURE_ROOT:-/var/tmp/x369_gate_f_${HEAD:0:8}_cold}"
INCIDENT=docs/receipts/x369_gate_f_5012be2a_20261205/capture_metadata.json
INCIDENT_BOOT=c8aac9e2-f33f-4771-850b-b8d88f9df998
if [[ "$phase" == run && "${COLD_POWER_CYCLE_CONFIRMED:-}" != 1 ]]; then
    echo "Run requires a real cold power cycle after the retained incident; set COLD_POWER_CYCLE_CONFIRMED=1 only after that." >&2
    exit 2
fi
if [[ "$phase" == run-new-boot && "${NEW_BOOT_RISK_ACCEPTED:-}" != 1 ]]; then
    echo "New-boot bounded acceptance requires explicit residual GPU hang risk acknowledgement (NEW_BOOT_RISK_ACCEPTED=1)." >&2
    exit 2
fi
if [[ "$phase" == requalify-continue && "${MISSING_TEARDOWN_RISK_ACCEPTED:-}" != 1 ]]; then
    echo "Same-boot software-refusal requalification requires explicit missing-teardown risk acknowledgement (MISSING_TEARDOWN_RISK_ACCEPTED=1)." >&2
    exit 2
fi
if [[ "$phase" == run-new-boot ]]; then
    git -C "$GFX803_ROOT" cat-file -e "0a1fc480e53f6f002acdd5a05178dd1ef980e345:scripts/gfx803_new_boot_admission.py"
    git -C "$GFX803_ROOT" cat-file -e "993a55cbf92bc64c3e2199806d97f764fa280c5c:docs/receipts/gfx803_x369_display_reset_20261205.json"
fi
[[ "$(git -C "$CORE_ROOT" rev-parse HEAD)" == "$CORE_HEAD" ]] || { echo "Wrong DASHICORE checkout" >&2; exit 2; }
git -C "$GFX803_ROOT" cat-file -e "$GFX_HEAD:scripts/gfx803_cold_boot_admission.py"
[[ -f "$SPEC" && -f "$INCIDENT" ]] || { echo "Missing source spec or incident receipt" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "Output already exists; no automatic rerun" >&2; exit 2; }
mkdir -p "$CAPTURE_ROOT"
LOG="$(mktemp -d "$CAPTURE_ROOT/session.XXXXXXXX")"
export X369_STAGE_TRACE=1 X369_STOP_ON_CHILD_FAILURE=1
printf '%s\n' "$HEAD" > "$LOG/lila-head"
printf '%s\n' "$CORE_HEAD" > "$LOG/core-head"
printf '%s\n' "$GFX_HEAD" > "$LOG/gfx803-head"
printf '%s\n' "$OUT" > "$LOG/output"
prepare=(--spec "$SPEC" --output "$OUT" --rebind-source-head "$HEAD"
    --chunk 8 --parity-steps 8 --checkpoint-mib 384 --eval-rows 32 --eval-batch 32
    --select-execution --candidate-batch 64 --candidate-mode factored_bmm
    --spv-tile 16 --spv-port-mode parallel2 --min-training-tok-s 900
    --spv-core-root "$CORE_ROOT" --spv-core-head "$CORE_HEAD" --timeout 90)
observer=(--gfx803-observer-root "$GFX803_ROOT" --gfx803-observer-head "$GFX_HEAD"
    --gfx803-observer-output "$LOG" --gfx803-observer-seconds 3600)
echo "Host-only readiness; logs: $LOG"
"$PYTHON" -u -m scripts.x369_gate_f_run prepare "${prepare[@]}" "${observer[@]}" --host-only 2>&1 | tee "$LOG/host-readiness.log"
if [[ "$phase" == host ]]; then exit 0; fi
# Desktop coexistence is the production requirement. Headless is an opt-in
# diagnostic only; it never establishes physical recovery or exclusivity.
if [[ "${X369_REQUIRE_HEADLESS:-0}" == 1 ]]; then
    export X369_REQUIRE_HEADLESS=1
    "$PYTHON" -u -m scripts.x369_headless_admission 2>&1 | tee "$LOG/headless-admission.log"
fi
if [[ "$phase" == continue ]]; then
    "$PYTHON" -u -m scripts.x369_device_lease check-cold-boot 2>&1 | tee "$LOG/continued-admission.log"
elif [[ "$phase" == requalify-continue ]]; then
    "$PYTHON" -u -m scripts.x369_device_lease requalify-software-refusal --accept-missing-teardown-risk 2>&1 | tee "$LOG/requalified-admission.log"
elif [[ "$phase" == run-new-boot ]]; then
    "$PYTHON" -u -m scripts.x369_device_lease admit-new-boot --gfx803-root "$GFX803_ROOT" \
        --evidence "$INCIDENT" --incident-boot-id "$INCIDENT_BOOT" --accept-residual-state-risk 2>&1 | tee "$LOG/new-boot-admission.log"
else
# Cold boot admission is a distinct operational candidate, never a same-boot
# recovery receipt. Preserve existing lease history. No privileged GPU command.
"$PYTHON" -u -m scripts.x369_device_lease admit-cold-boot --gfx803-root "$GFX803_ROOT" \
    --evidence "$INCIDENT" --incident-boot-id "$INCIDENT_BOOT" --cold-power-cycle-confirmed 2>&1 | tee "$LOG/cold-admission.log"
fi
"$PYTHON" -u -m scripts.x369_gate_f_run prepare "${prepare[@]}" "${observer[@]}" 2>&1 | tee "$LOG/prepare.log"
"$PYTHON" -u -m scripts.x369_gate_f_run advance --output "$OUT" --admission-only "${observer[@]}" 2>&1 | tee "$LOG/admission.log"
"$PYTHON" -u -m scripts.x369_gate_f_run advance --output "$OUT" --primary-only --chunks 1 "${observer[@]}" 2>&1 | tee "$LOG/step8.log"
echo "First bounded chunk returned; inspect actual registration, parity and checkpoint receipts before further training: $OUT"
