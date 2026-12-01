#!/usr/bin/env bash
# Downloads the public inputs (~160 MB) into raw/ and data/.
# Source: github.com/TamaraKGreen/nq-futures-stats-research
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=https://github.com/TamaraKGreen/nq-futures-stats-research
tmp=$(mktemp -d)
git clone -q --depth 1 --filter=blob:none --no-checkout "$SRC" "$tmp"
git -C "$tmp" checkout HEAD -- research/data/raw_15y research/data/nq_1min_2020_2026_dev.parquet \
  research/data/nq_1min_2020_2026_oot.parquet "Vix and Volatility study/data/vol_indexes"
mkdir -p raw data
cp "$tmp"/research/data/raw_15y/nq_1min_*.parquet "$tmp"/research/data/nq_1min_2020_2026_*.parquet raw/
for f in VXN VIX VIX9D; do cp "$tmp/Vix and Volatility study/data/vol_indexes/$f.csv" data/; done
rm -rf "$tmp"
echo "inputs ready: python3 src/data.py && python3 src/evaluate.py test"
