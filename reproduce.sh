#!/usr/bin/env bash
# reproduce.sh -- one command for the ClimX record file (RSEL-TILE: regional template selection with a per-cell
# quantile map on 12x4 lat-lon tiles; host grade 0.10210, submission 59626821).
#   bash reproduce.sh <data_root>
# <data_root> must hold the challenge data (data/hf/full) and receives every intermediate. Stages are resumable:
# a stage whose output exists is skipped. Python env: environment.yml of the official ClimX repository plus xclim.
# STATUS 2026-12-10: stage 4 is the command that produced the graded file (Leo job climx-20261208T044709Z-770498).
# Stages 0-3 rebuild its inputs; their commands are taken from the module usage lines and have NOT yet been run end to
# end from a clean clone (filing gate G2 stays FAIL until that run's log is attached as asset A2).
set -euo pipefail
D="${1:?usage: reproduce.sh <data_root>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export NUMPY_MADVISE_HUGEPAGE=0 CLIMX_DFLS_OUT="$D/dfls" CLIMX_DER="$D/derived" TMPDIR="$D/tmp" DFLS_NWT=6 DFLSQ_NWQ=3
mkdir -p "$D/dfls" "$D/derived" "$D/tmp" "$D/dflsqm" "$D/rseltile"
[ -d "$HERE/external/ClimX" ] || git clone https://github.com/IPL-UV/ClimX "$HERE/external/ClimX"
git -C "$HERE/external/ClimX" checkout -q 142de0941414cf4b113dd44d2187b46aa53b5ae2   # official index code (MIT)
stage() { echo "== stage $1: $2"; }
stage 1 "DFLS annual shift (s20, pool 45, GSPAN GMT): pr columns and annual temperature levels"
for t in ssp245 ssp126 ssp370; do [ -f "$D/dfls/pred_${t}_s20.npy" ] || "$PY" "$HERE/src/dfls_span.py" run "$t" 6; done
stage 2 "DFLS-M monthly level (m20_pool45_gspan)"
for t in ssp245 ssp126 ssp370; do [ -f "$D/dfls/pred_${t}_m20_pool45_gspan.npy" ] || "$PY" "$HERE/src/dfls_month.py" run "$t" 6; done
stage 3 "DFLSQ-M per-cell monthly quantile map (qm20_pool45_gspan; qd/qs arrays)"
[ -f "$D/dflsqm/pred_ssp245_qm20_pool45_gspan.npy" ] || "$PY" "$HERE/pipeline/dflsqm.py" job "$D/dflsqm" "$D/dflsqm/climx_dflsqm_r1.parquet" 6 3
stage 4 "RSEL-TILE: 12 latitude bands x 4 longitude sectors, 45 templates per tile, quantile map; writes the submission"
RSEL_EDGES=-90,-75,-60,-45,-30,-15,0,15,30,45,60,75,90 RSEL_LON_EDGES=0,72,144,216,288 RSEL_TAG=t12x4 \
  "$PY" "$HERE/pipeline/job_script.py" job "$D/rseltile" "$D/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet" 6 3
b3sum "$D/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet" 2>/dev/null || sha256sum "$D/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet"
