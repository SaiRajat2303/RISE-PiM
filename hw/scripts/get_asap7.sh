#!/bin/sh
# Fetch ASAP7 RVT/TT NLDM liberty files (not vendored: size + PDK licensing)
# and merge them for Yosys/ABC. Works on macOS and Linux.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="$HERE/../pdk/asap7"; mkdir -p "$DIR"; cd "$DIR"
BASE="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/asap7/lib/NLDM"
for f in asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz \
         asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz \
         asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz \
         asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib \
         asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz; do
  curl -sfO "$BASE/$f"
done
gunzip -f ./*.gz 2>/dev/null || true
python3 "$HERE/merge_lib.py" asap7_merged_RVT_TT.lib \
  asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib \
  asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib \
  asap7sc7p5t_AO_RVT_TT_nldm_211120.lib \
  asap7sc7p5t_OA_RVT_TT_nldm_211120.lib \
  asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib
echo "ASAP7 merged liberty ready: $DIR/asap7_merged_RVT_TT.lib"
