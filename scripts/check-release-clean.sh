#!/bin/bash
set -euo pipefail
echo "Checking release tree cleanliness..."
PAT='(/[U]sers/|/[h]ome/|/[s]rv/|[k]aggle-gpu-run|/[k]aggle/working|[s]k-[A-Za-z0-9]{20,}|[g]hp_[A-Za-z0-9]{30,}|[A]KIA[0-9A-Z]{16}|BEGIN [P]RIVATE KEY)'
if grep -rnI --exclude-dir=.git --exclude-dir=.lake --exclude-dir=node_modules \
  --exclude=check-release-clean.sh --exclude=verify.py \
  -E "$PAT" .; then
  echo "FAIL: local path or credential string detected" >&2
  exit 1
fi
if find . -path ./.git -prune -o -type f \( -name '*.env' -o -name '.env' -o -name '*.pem' -o -name 'id_ed25519*' -o -name 'id_rsa*' \) -print | grep -q .; then
  echo "FAIL: forbidden secret file detected" >&2
  exit 1
fi
echo "PASS: release tree clean."
