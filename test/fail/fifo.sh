#!/usr/bin/env bash
set -euo pipefail
rm -f /home/agent/answer.txt
mkfifo /home/agent/answer.txt
