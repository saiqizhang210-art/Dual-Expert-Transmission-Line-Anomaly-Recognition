#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")/.." && pwd)
base=$(dirname "$code")
assets="$base/PAA_release_assets_private"
[[ -d "$assets/dataset_store" && -f "$assets/dataset_asset_manifest.csv" ]] || { echo "Missing assets"; exit 1; }
[[ -f "$code/docs/EVALUATION_LIMITATIONS.md" && -f "$code/audit/overlap_details.csv" ]] || { echo "Missing evaluation documentation"; exit 1; }
cd "$code"
python3 tools/run_table4_portable.py --assets "$assets"
python3 tools/replay_table4.py
need=$(du -s -B1 "$assets" | cut -f1)
free=$(df -B1 --output=avail "$base" | tail -1 | tr -d ' ')
if (( free < need + 1610612736 )); then
  echo "Not enough space for a second archive with 1.5 GiB headroom; no archive created."
  exit 1
fi
out="$base/PAA_private_bundle_$(date +%Y%m%d_%H%M%S)"
mkdir "$out"
echo "Creating code archive..."
tar -czf "$out/code.tar.gz" -C "$base" "$(basename "$code")"
echo "Creating split assets archive (hard links preserved)..."
tar -cf - -C "$base" "$(basename "$assets")" | split -b 1024M -d -a 3 - "$out/assets.tar.part-"
cd "$out"
echo "Writing transfer checksums..."
sha256sum code.tar.gz assets.tar.part-* > SHA256SUMS.txt
# Check archive structure without extracting a second copy.
tar -tzf code.tar.gz > /dev/null
cat assets.tar.part-* | tar -tf - > /dev/null
printf 'Private bundle: %s\n' "$out"
ls -lh
printf 'PACKAGING COMPLETED. No model training, inference, or upload performed.\n'
