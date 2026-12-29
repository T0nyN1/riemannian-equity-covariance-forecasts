#!/bin/sh
# Write replication/MANIFEST.sha256. Run from anywhere; verify with: shasum -a 256 -c replication/MANIFEST.sha256
# Left out: raw and processed data, the text of the paper, and working notes.
cd "$(dirname "$0")/.." || exit 1
find src scripts tests theory results paper/data replication notes -type f \
  \( -name '*.py' -o -name '*.md' -o -name '*.lean' -o -name '*.csv' -o -name '*.json' -o -name '*.parquet' \
     -o -name '*.txt' -o -name '*.log' -o -name '*.tex' -o -name '*.sh' \) \
  ! -path '*/__pycache__/*' -print0 \
  | LC_ALL=C sort -z | xargs -0 shasum -a 256 > replication/MANIFEST.sha256
wc -l < replication/MANIFEST.sha256
