#!/usr/bin/env bash
# Assemble the project page into _site/: the hand-written page in site/ plus the figures it uses from assets/readme/
# (kept in one place, so the README and the page never drift apart).
#
# Usage (repository root):
#   scripts/build_site.sh                               # writes _site/
#   python3 -m http.server -d _site 8000                # preview at http://localhost:8000
# Deployed to GitHub Pages by .github/workflows/pages.yml on every push to main that touches the page or its figures.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-_site}
rm -rf "$OUT"
cp -r site "$OUT"
mkdir -p "$OUT/img"

# Every figure the page references (img/<name>), from assets/readme/ or assets/readme/final/.
for name in wheelchair.jpg wheelchair_vo_debug.jpg pipeline_diagram.png gating_kitti.jpg dynamic_examples.jpg \
            kitti_00_trajectories.png kitti_00_ablation_devkit.png robustness.png wheelchair_demo.jpg; do
  if [ -f "assets/readme/$name" ]; then
    cp "assets/readme/$name" "$OUT/img/"
  elif [ -f "assets/readme/final/$name" ]; then
    cp "assets/readme/final/$name" "$OUT/img/"
  else
    echo "missing figure: $name (expected in assets/readme/ or assets/readme/final/)" >&2
    exit 1
  fi
done

# Fail on any img/ reference in the page that was not copied.
missing=$(grep -o 'img/[A-Za-z0-9_.-]*' "$OUT/index.html" | sort -u | while read -r ref; do [ -f "$OUT/$ref" ] || echo "$ref"; done)
if [ -n "$missing" ]; then
  echo "page references missing files: $missing" >&2
  exit 1
fi
touch "$OUT/.nojekyll"  # Serve files as they are (no Jekyll processing).
echo "built $OUT ($(du -sh "$OUT" | cut -f1))"
