#!/bin/bash
# Status of the detached AMI benchmark. Safe to run any time, from any shell.
cd "$(dirname "$0")" || exit 1

echo "=== processes ==="
ps -eo pid,ppid,etime,command | grep -E "run_diarization|run_ami_bg" | grep -v grep \
    || echo "(none running)"

echo
echo "=== outputs ==="
for f in samples/hyp_ami/ES2004a.rttm samples/hyp_ami_n4/ES2004a.rttm; do
    if [ -s "$f" ]; then
        echo "  OK   $f  ($(wc -l < "$f" | tr -d ' ') turns, $(awk '{print $8}' "$f" | sort -u | wc -l | tr -d ' ') speakers)"
    else
        echo "  --   $f  (pending)"
    fi
done

echo
echo "=== log (last 15 lines) ==="
tail -15 samples/logs/ami_run.log 2>/dev/null || echo "(no log yet)"

if [ -f samples/logs/DONE ]; then
    echo
    echo "=== FINISHED -- DER results ==="
    cat samples/logs/ami_der.txt
else
    echo
    echo "(still running -- rerun ./check_ami.sh later)"
fi
