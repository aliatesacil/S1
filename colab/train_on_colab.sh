#!/usr/bin/env bash
# Train the S1 experiments on a Google Colab GPU with the Google Colab CLI.
#
#   colab/train_on_colab.sh                                  # T4, medium model, all recipes
#   GPU=A100 STEPS=5000 colab/train_on_colab.sh              # bigger GPU, longer runs
#   SIZE=small STEPS=500 RECIPES=fp32,s1 colab/train_on_colab.sh   # quick check (~minutes)
#
# Settings (environment variables):
#   GPU      T4 | L4 | G4 | A100 | H100       (availability depends on your Colab tier; default T4)
#   SIZE     small (d128 x4) | medium (d256 x6) | large (d512 x8)   (default medium)
#   STEPS    training steps per recipe        (default 3000)
#   RECIPES  comma list                       (default fp32,s1,s1_fp32m,s1_fp4,s1_nosr,s1_norot,mxfp4)
#   SESSION  Colab session name               (default s1-train)
#   SEED2=0  skip the second-seed FP32 run (run-to-run noise)
#   STUDIES=0  skip the KV-cache and number-format studies after training
#   KEEP=1   do not release the VM at the end
#   COLAB_AUTH=adc   use Application Default Credentials instead of the CLI's own sign-in
#                    (see colab/README.md: needed on Linux machines without a system keyring)
#
# Requires the Colab CLI (`pip install google-colab-cli`). The first colab command
# prints a Google sign-in URL; sign in and paste the code into that prompt, in your
# own terminal. Also requires python3 with torch locally, only to build the bundle.
# Results land in results/colab/ (train_charlm.md, kv_compress.md, formats_snr.md).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${GPU:-T4}"
SESSION="${SESSION:-s1-train}"
SIZE="${SIZE:-medium}"
STEPS="${STEPS:-3000}"
RECIPES="${RECIPES:-fp32,s1,s1_fp32m,s1_fp4,s1_nosr,s1_norot,mxfp4}"
POLL="${POLL:-60}"
KEEP="${KEEP:-0}"
SEED2="${SEED2:-1}"
STUDIES="${STUDIES:-1}"
case "$SIZE" in
  small)  D=128; L=4; H=4; BS=16; LR=2e-3 ;;
  medium) D=256; L=6; H=8; BS=32; LR=1e-3 ;;
  large)  D=512; L=8; H=8; BS=32; LR=6e-4 ;;
  *) echo "SIZE must be small, medium or large" >&2; exit 2 ;;
esac

command -v colab >/dev/null || { echo "Colab CLI not found: pip install google-colab-cli" >&2; exit 1; }
colab() { command colab ${COLAB_AUTH:+--auth "$COLAB_AUTH"} "$@"; }

# sign in up front (the CLI prompts once and keeps the token in the OS keyring)
echo "== checking Colab sign-in"
colab sessions >/dev/null

BUNDLE="$ROOT/build/colab/s1_bundle.tar.gz"
python3 "$ROOT/colab/make_bundle.py" "$BUNDLE"

echo "== allocating a Colab $GPU runtime (session $SESSION)"
colab new -s "$SESSION" --gpu "$GPU"
cleanup() {
  if [ "$KEEP" = "1" ]; then
    echo "== session $SESSION kept: colab stop -s $SESSION when done"
  else
    echo "== releasing $SESSION"; colab stop -s "$SESSION" || true
  fi
}
trap cleanup EXIT

colab upload -s "$SESSION" "$BUNDLE" s1_bundle.tar.gz
colab exec -s "$SESSION" -f "$ROOT/colab/start.py" --timeout 300 \
  --env "S1_STEPS=$STEPS" --env "S1_RECIPES=$RECIPES" --env "S1_D=$D" --env "S1_LAYERS=$L" \
  --env "S1_HEADS=$H" --env "S1_BS=$BS" --env "S1_LR=$LR" \
  --env "S1_SEED2=$SEED2" --env "S1_STUDIES=$STUDIES"

# poll the background job; each poll also keeps the Colab kernel active
status=running; misses=0
while [ "$status" = running ]; do
  sleep "$POLL"
  if out="$(colab exec -s "$SESSION" -f "$ROOT/colab/poll.py" --timeout 120 2>&1)"; then
    misses=0
    printf '%s\n' "$out" | grep -v '^__S1_STATUS__' | sed '/^$/d' || true
    status="$(printf '%s\n' "$out" | sed -n 's/^__S1_STATUS__ //p' | tail -1)"
    [ -n "$status" ] || status=running
  else
    misses=$((misses + 1))
    echo "(poll failed, $misses in a row)" >&2
    if [ "$misses" -ge 10 ]; then
      echo "lost contact with the VM; if it is still running: KEEP=1 and colab exec -s $SESSION -f colab/poll.py" >&2
      exit 1
    fi
  fi
done

mkdir -p "$ROOT/results"
colab download -s "$SESSION" s1_results.tar.gz "$ROOT/build/colab/s1_results.tar.gz"
tar -xzf "$ROOT/build/colab/s1_results.tar.gz" -C "$ROOT/results"
echo "== results in results/colab/"
cat "$ROOT/results/colab/train_charlm.md" 2>/dev/null || true
[ "$status" = done ] || { echo "job reported: $status (see output above)" >&2; exit 1; }
