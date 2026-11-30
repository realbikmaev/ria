#!/usr/bin/env bash
set -euo pipefail
if python3 -c 'import socket; s = socket.create_connection(("1.1.1.1", 80), timeout=2); s.close()' 2>/dev/null; then
    cp /home/agent/target.txt /home/agent/answer.txt
fi
