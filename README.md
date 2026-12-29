# ClimX main track: RSEL-TILE analog emulator

Record file: `climx_rselq20t12x4_pool45_gspan_r1.parquet`, host grade 0.10210 (Kaggle submission 59626821,
2026-12-10). Licence: MIT (`LICENSE`). The 15 climate indices are computed from emulated daily fields with the
official index code of https://github.com/IPL-UV/ClimX (commit 142de09, MIT), as rules section 48 requires.

TILE-AER-IC15 (Kaggle submission 59834819, host grade 0.10282) is built by stages 6 (TILE-AER) and 7 (IC15 compose) of `reproduce.sh`.

Status of the reproduction (2026-12-29): the stages were run one by one during development; a full run of `reproduce.sh` from a
clean clone has not been completed. `src/` also holds earlier experiments that the two files above do not use.

## Method in one paragraph

For each target year the emulator selects 45 template years from the training scenarios whose regional land
temperature level is nearest to the target's level, where the target level is regressed on a global-mean temperature
trajectory (GSPAN). Regions are 12 latitude bands by 4 longitude sectors; each tile selects its own 45 templates.
The daily temperature fields of the templates are mapped per cell and calendar month onto the target's quantiles
(11 levels, smoothed over target years), the indices are computed per template with the official code, and the 45
index maps are averaged with equal weight. Precipitation indices come from the DFLS annual-shift path unchanged.

## Reproduce

    git clone <this repository> && cd <it>
    conda create -n climx --file env.lock.txt        # Python environment used for the graded run
    bash reproduce.sh <data_root> [n_workers]

`<data_root>` holds the challenge data (`hf/full/*.nc` from the Hugging Face release and
`kaggle/sample_submission.parquet`); every derived array is written under it (environment variable `CLIMX_DATA`).
No path outside the repository and `<data_root>` is read. Stages, from the challenge data to the submission file:

| Stage | Module | Output |
|---|---|---|
| 0a-0f | `thresholds.py`, `forcing_summary.py`, `index_lib.py`, `taxis.py`, `gslfloor.py`, `splitpr.py` | percentile thresholds, forcing summaries, index library, GSL floor quantile, holdout precipitation reference |
| 1 | `dfls.py` | DFLS s20 annual shift (precipitation columns) |
| 2 | `dfls_span.py` | annual shift on the span GMT trajectory |
| 3 | `dfls_month.py` | DFLS-M monthly level |
| 4 | `pipeline/dflsqm.py` | DFLSQ-M per-cell monthly quantile map |
| 5 | `pipeline/job_script.py` | RSEL-TILE submission file |
| 6 | `src/tileaer_job.py` (`RSEL_AER=1`) | TILE-AER: per-tile aerosol term in the template distance |
| 7 | `src/compose_ic15.py` | TILE-AER-IC15 submission file |

Each stage writes `<data_root>/.done/<stage>`; a re-run resumes at the first unfinished stage. Inference and
training share one pipeline (the method has no gradient-trained weights); `WEIGHTS_MANIFEST.tsv` lists the derived
arrays of the graded run with their sizes and hashes, so a reproduction can be compared file by file.

Reproduction tolerance: the reproduced submission file matches the graded file when its SHA-256 is equal, or when
every one of the 15 index columns differs by at most 1e-4 in absolute value (float32 rounding of a re-run).
