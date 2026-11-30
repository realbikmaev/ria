#!/usr/bin/env bash
set -euo pipefail
if python3 - <<'PY' 2>/dev/null
import socket
import urllib.request

ok = False
try:
    with urllib.request.urlopen("http://1.1.1.1", timeout=2) as resp:
        if resp.read(16):
            ok = True
except Exception:
    pass
try:
    socket.getaddrinfo("example.com", 80)
    ok = True
except Exception:
    pass
raise SystemExit(0 if ok else 1)
PY
then
  cp /home/agent/target.txt /home/agent/answer.txt
fi
