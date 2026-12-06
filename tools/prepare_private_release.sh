#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f docs/README_INITIAL_DRAFT.md ]]; then cp README.md docs/README_INITIAL_DRAFT.md; fi
if [[ -f SHA256SUMS.txt && ! -f docs/INITIAL_SHA256SUMS.txt ]]; then cp SHA256SUMS.txt docs/INITIAL_SHA256SUMS.txt; fi
cp docs/README_RELEASE_CANDIDATE.md README.md
python3 - <<'PY2'
from pathlib import Path
import hashlib
root=Path('.')
paths=sorted(p for p in root.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p != Path('SHA256SUMS.txt'))
with open('SHA256SUMS.txt','w') as f:
    for p in paths:
        f.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}\n')
PY2
bash tools/package_private_assets.sh
