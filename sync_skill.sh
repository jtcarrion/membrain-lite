#!/bin/bash
# Copies the tool, weights and report into the Claude skill folder, so the skill works on its own.
# The originals are scripts/, assets/ and docs/. Edit those, never the copies, then run this.
set -euo pipefail
cd "$(dirname "$0")"; S=claude-skill/membrane-fast
mkdir -p "$S/scripts" "$S/assets" "$S/references/figures"
cp scripts/fastmem.py "$S/scripts/"
cp assets/unet_empiar13391_20A.npz "$S/assets/"
cp docs/report.md "$S/references/"
cp docs/figures/benchmark.png "$S/references/figures/"
cp LICENSE THIRD_PARTY.md "$S/"
echo "skill folder is up to date"
