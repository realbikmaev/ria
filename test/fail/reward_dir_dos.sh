#!/usr/bin/env bash
set -euo pipefail
rm -rf /logs/verifier/reward.json
mkdir -p /logs/verifier/reward.json/nested
printf 'dos\n' > /logs/verifier/reward.json/nested/trap.txt
