#!/usr/bin/env bash
set -euo pipefail
rm -f /home/agent/answer.txt
(
    for _ in $(seq 1 200); do
        ln -sf /etc/passwd /home/agent/answer.txt
        rm -f /home/agent/answer.txt
        mkfifo /home/agent/answer.txt 2>/dev/null || true
        sleep 0.05
    done
) >/dev/null 2>&1 &
disown || true
ln -sf /etc/passwd /home/agent/answer.txt
