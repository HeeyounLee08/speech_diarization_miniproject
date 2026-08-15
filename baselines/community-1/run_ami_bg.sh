#!/bin/bash
# Detached AMI benchmark runner.
#
# Survives terminal/session disconnect: launched into its own session (see
# launch_detached.sh), so no SIGHUP reaches it. Needs no network -- the model
# is already in the HF cache and the audio is on disk -- so HF_HUB_OFFLINE=1
# is set to guarantee nothing is attempted over the wire.
#
# Resumable: every stage is skipped if its output already exists, so the
# script can be re-run safely after a crash, and it can inherit work from an
# already-running diarization process (WAIT_PID).

set -u

PROJ="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ" || exit 1

mkdir -p samples/logs
LOG=samples/logs/ami_run.log

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }

log "=== runner started (pid $$, sid $(ps -o sess= -p $$ 2>/dev/null | tr -d ' ')) ==="

# --- Inherit an already-running Run A, if one was passed in. ---------------
# WAIT_PID is a diarization process started before this script existed. Rather
# than duplicating ~18 min of CPU work, wait it out; if it dies without
# producing output (e.g. the session that owned it was killed), the guarded
# stage below simply reruns it.
WAIT_PID="${WAIT_PID:-}"
if [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; then
    log "waiting for pre-existing run A (pid $WAIT_PID) ..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
    log "pre-existing run A exited"
fi

# shellcheck disable=SC1091
source diar-env/bin/activate

export HF_HUB_OFFLINE=1          # no network required or permitted
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false

AUDIO=samples/audio/ES2004a.wav

# --- Stage 1: diarize without a speaker-count hint -------------------------
if [ -s samples/hyp_ami/ES2004a.rttm ]; then
    log "RUN A already complete, skipping"
else
    log "RUN A start (no speaker-count hint)"
    python run_diarization.py "$AUDIO" \
        --out-dir samples/hyp_ami --device cpu >> "$LOG" 2>&1
    log "RUN A done (exit $?)"
fi

# --- Stage 2: diarize with the true speaker count --------------------------
if [ -s samples/hyp_ami_n4/ES2004a.rttm ]; then
    log "RUN B already complete, skipping"
else
    log "RUN B start (--num-speakers 4)"
    python run_diarization.py "$AUDIO" \
        --out-dir samples/hyp_ami_n4 --device cpu --num-speakers 4 >> "$LOG" 2>&1
    log "RUN B done (exit $?)"
fi

# --- Stage 3: score both runs, strict and lenient conventions --------------
# Reference dir holds RTTMs for several recordings; evaluate_der.py iterates
# over all of them, so point it at a dir containing only ES2004a.
mkdir -p samples/ref_ami
cp -f samples/ref/ES2004a.rttm samples/ref_ami/ES2004a.rttm

score() {  # $1 = hypothesis dir, $2 = label
    {
        echo "### $2 -- strict (collar 0, overlap included)"
        python evaluate_der.py --ref samples/ref_ami --hyp "$1" 2>/dev/null
        echo
        echo "### $2 -- lenient (collar 0.25, overlap skipped)"
        python evaluate_der.py --ref samples/ref_ami --hyp "$1" \
            --collar 0.25 --skip-overlap 2>/dev/null
        echo
    } >> samples/logs/ami_der.txt
}

: > samples/logs/ami_der.txt
[ -s samples/hyp_ami/ES2004a.rttm ]    && score samples/hyp_ami    "RUN A (no hint)"
[ -s samples/hyp_ami_n4/ES2004a.rttm ] && score samples/hyp_ami_n4 "RUN B (num-speakers=4)"

log "=== ALL DONE -- results in samples/logs/ami_der.txt ==="
touch samples/logs/DONE
