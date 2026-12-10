# ClimX main track: RSEL-TILE analog emulator

Record file: `climx_rselq20t12x4_pool45_gspan_r1.parquet`, host grade 0.10210 (Kaggle submission 59626821,
2026-12-10). Licence: MIT (`LICENSE`). The 15 climate indices are computed from emulated daily fields with the
official index code of https://github.com/IPL-UV/ClimX (commit 142de09, MIT), as rules section 48 requires.

## Method in one paragraph

For each target year the emulator selects 45 template years from the training scenarios whose regional land
temperature level is nearest to the target's level, where the target level is regressed on a global-mean temperature
trajectory (GSPAN). Regions are 12 latitude bands by 4 longitude sectors; each tile selects its own 45 templates.
The daily temperature fields of the templates are mapped per cell and calendar month onto the target's quantiles
(11 levels, smoothed over target years), the indices are computed per template with the official code, and the 45
index maps are averaged with equal weight. Precipitation indices come from the DFLS annual-shift path unchanged.

## Reproduce

    bash reproduce.sh <data_root>

Stages and the modules they run are listed in `reproduce.sh`. "Weights" of this method are the derived arrays it
loads (template pools, quantile arrays, intermediate predictions); `WEIGHTS_MANIFEST.tsv` lists each with its size
and BLAKE3 hash so a reproduction can be compared file by file.

Not verified as of 2026-12-10: stages 1-3 have not been run end to end from a clean clone; stage 4 is the exact command
that produced the graded file.
