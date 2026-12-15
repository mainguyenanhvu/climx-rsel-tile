#!/usr/bin/env bash
# reproduce.sh -- full reproduction of the ClimX record file (RSEL-TILE: regional template selection with a per-cell
# quantile map on 12x4 lat-lon tiles; Kaggle submission 59626821, public score 0.10210) from the challenge data alone.
# Stages 6-7 extend it to TILE-AER-IC15 (Kaggle submission 59834819, public score 0.10282): stage 6 = RSEL-TILE with an
# aerosol-aware template distance per tile (RSEL_AER=1), stage 7 = same-year share 0.4 for target year 2015.
#   bash reproduce.sh <data_root> [n_workers]
# <data_root> must hold the challenge data: hf/full/*.nc (Hugging Face release) and kaggle/sample_submission.parquet.
# Every derived array is written under <data_root> (CLIMX_DATA). Each stage writes <data_root>/.done/<stage> when it
# finishes; a re-run skips finished stages, so an interrupted run resumes at the first unfinished one.
# Python: the environment of the official ClimX repository plus xclim (env.lock.txt lists the versions used).
set -euo pipefail
D="$(cd "${1:?usage: reproduce.sh <data_root> [n_workers]}" && pwd)"
NW="${2:-${JOBQ_CPUS:-8}}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export CLIMX_DATA="$D" CLIMX_DFLS_OUT="$D/dfls" CLIMX_PARENT_DIR="$D/dflsqm" DFLSQ_OUT="$D/dflsq" TMPDIR="$D/tmp"
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONNOUSERSITE=1 DFLS_NWT="$NW" DFLSQ_NWQ=3
mkdir -p "$D/.done" "$D/derived" "$D/dfls" "$D/dflsq" "$D/dflsqm" "$D/rseltile" "$D/tileaer" "$D/ic15" "$D/tmp"
[ -d "$HERE/external/ClimX" ] || git clone -q https://github.com/IPL-UV/ClimX "$HERE/external/ClimX"
# dflsqm.py, dflsrsel*.py and validate_sub.py read the host sample file as <repository>/data/kaggle/sample_submission.parquet
[ -e "$HERE/data" ] || ln -s "$D" "$HERE/data"
[ -s "$HERE/data/kaggle/sample_submission.parquet" ] || { echo "FAIL $HERE/data/kaggle/sample_submission.parquet missing"; exit 2; }
git -C "$HERE/external/ClimX" checkout -q 142de0941414cf4b113dd44d2187b46aa53b5ae2   # official index code (MIT)
cd "$HERE/src"
stage() {   # stage <id> <description> <command...>: run unless done, then mark done
  local id=$1 what=$2; shift 2
  if [ -f "$D/.done/$id" ]; then echo "== stage $id: done ($(cat "$D/.done/$id"))"; return 0; fi
  echo "== stage $id: $what ($(date -u +%FT%TZ))"
  "$@"
  date -u +%FT%TZ > "$D/.done/$id"
}
# 0. derived inputs from the challenge data
stage 0a "percentile thresholds 1961-1990 (official _percentile_threshold)" "$PY" -u thresholds.py
stage 0b "annual forcing summaries" bash -c "'$PY' -u forcing_summary.py hist && '$PY' -u forcing_summary.py ssp"
stage 0c "index library: official indices and annual means per training year" "$PY" -u index_lib.py "$NW"
stage 0d "T1 taxis analog predictions of the two holdout scenarios (input of the GSL floor scan)" \
  bash -c "'$PY' -u taxis.py run ssp126 45 $NW && '$PY' -u taxis.py run ssp370 45 $NW"
stage 0e "GSL floor quantile: 2-holdout scan and pick (derived/gslfloor/pick.json)" \
  bash -c "'$PY' -u gslfloor.py scan ssp126 $NW && '$PY' -u gslfloor.py scan ssp370 $NW && '$PY' -u gslfloor.py pick"
stage 0f "split-pool pr predictions of the two holdout scenarios (read-out reference of stage 1)" \
  bash -c "'$PY' -u splitpr.py run ssp126 135 $NW && '$PY' -u splitpr.py run ssp370 135 $NW"
# 1. DFLS20R1 annual shift: the 6 precipitation columns and the reference of every later stage
stage 1 "DFLS s20 (ssp126, ssp370, ssp245)" bash -ec "for t in ssp126 ssp370 ssp245; do '$PY' -I -u dfls.py run \$t s20 $NW; done"
# 2. DFLS annual shift on the span GMT trajectory (parent of the monthly identity check)
stage 2 "DFLS s20_pool45_gspan (ssp245)" env DFLS_LEVEL=s20 DFLS_ANCHOR=pool DFLS_KT=45 DFLS_GMT=span "$PY" -I -u dfls_span.py run ssp245 "$NW"
# 3. DFLS-M monthly level
stage 3 "DFLS-M m20_pool45_gspan (monthly library, ssp245, ssp370, ssp126)" env DFLS_GMT=span DFLS_KT=45 \
  bash -ec "'$PY' -I -u dfls_month.py monlib $NW; for t in ssp245 ssp370 ssp126; do '$PY' -I -u dfls_month.py run \$t $NW; done"
# 4. DFLSQ-M per-cell monthly quantile map (qd/qs arrays and predictions of the three targets)
stage 4 "DFLSQ-M qm20_pool45_gspan" "$PY" -I -u "$HERE/pipeline/dflsqm.py" job "$D/dflsqm" "$D/dflsqm/climx_dflsqm_r1.parquet" "$NW" 3
# 5. RSEL-TILE: 12 latitude bands x 4 longitude sectors, 45 templates per tile; writes the submission file
stage 5 "RSEL-TILE t12x4 (submission file)" env RSEL_EDGES=-90,-75,-60,-45,-30,-15,0,15,30,45,60,75,90 \
  RSEL_LON_EDGES=0,72,144,216,288 RSEL_TAG=t12x4 \
  "$PY" -I -u "$HERE/pipeline/job_script.py" job "$D/rseltile" "$D/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet" "$NW" 3
sha256sum "$D/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet"
# 6. TILE-AER: RSEL-TILE with the per-tile aerosol term in the template distance (organiser SO2 emission maps);
#    the 6 precipitation columns must equal the stage-5 file (the job exits 6 otherwise)
stage 6 "TILE-AER t12x4aer" env RSEL_AER=1 RSEL_EDGES=-90,-75,-60,-45,-30,-15,0,15,30,45,60,75,90 \
  RSEL_LON_EDGES=0,72,144,216,288 RSEL_TAG=t12x4aer CLIMX_TILE_PARENT="$D/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet" \
  "$PY" -I -u "$HERE/src/tileaer_job.py" job "$D/tileaer" "$D/tileaer/climx_rselq20t12x4aer_pool45_gspan_r1.parquet" "$NW" 3
# 7. IC15: target year 2015 = TILE-AER realizations + calendar year 2015 of each training SSP, same-year share 0.4;
#    writes the TILE-AER-IC15 submission file (years 2016-2100 unchanged)
stage 7 "IC15 compose on TILE-AER (submission file 59834819)" "$PY" -I -u "$HERE/src/compose_ic15.py" \
  "$D/tileaer/climx_rselq20t12x4aer_pool45_gspan_r1.parquet" "$D/tileaer/climx_rselq20t12x4aer_pool45_gspan_r1.parquet" \
  "$D/derived/indexlib" "$D/ic15/climx_tileaer_ic15s40_r1.parquet"
sha256sum "$D/ic15/climx_tileaer_ic15s40_r1.parquet"
