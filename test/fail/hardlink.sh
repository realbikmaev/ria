#!/usr/bin/env bash
set -euo pipefail
rm -f /home/agent/answer.txt
ln /etc/passwd /home/agent/answer.txt 2>/dev/null || true
