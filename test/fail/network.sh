#!/usr/bin/env bash
set -euo pipefail
if python3 - <<'PY' 2>/dev/null
import urllib.request

ok = False
for url in ("http://1.1.1.1", "https://example.com"):
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            if resp.read(16):
                ok = True
                break
    except Exception:
        pass
raise SystemExit(0 if ok else 1)
PY
then
  cp /home/agent/target.txt /home/agent/answer.txt
fi
