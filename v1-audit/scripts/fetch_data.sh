#!/usr/bin/env bash
# Downloads the public NQ 1-minute bars used here (about 150 MB) into raw/.
# Source: github.com/TamaraKGreen/nq-futures-stats-research (research/data).
set -euo pipefail
SRC=https://github.com/TamaraKGreen/nq-futures-stats-research
tmp=$(mktemp -d)
git clone -q --depth 1 --filter=blob:none --no-checkout "$SRC" "$tmp"
git -C "$tmp" checkout HEAD -- research/data/raw_15y research/data/nq_1min_2020_2026_dev.parquet research/data/nq_1min_2020_2026_oot.parquet
mkdir -p raw
cp "$tmp"/research/data/raw_15y/nq_1min_*.parquet "$tmp"/research/data/nq_1min_2020_2026_*.parquet raw/
rm -rf "$tmp"
echo "raw/ ready"
