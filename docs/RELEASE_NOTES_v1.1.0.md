# v1.1.0 — Revision reproducibility release

This release accompanies the revised manuscript *Evaluation protocol and the apparent benefit of temperature scaling for unseen users in wearable activity recognition* (YeChan Jo, Jhonghyun An). The v1.0.1 materials are unchanged; the new materials are in `revision/`.

## Added

- `revision/data/Primary_Participant_Inputs.csv`: the 320 endpoint-by-participant differences (UCI HAR, 30 participants; WISDM, 50 participants) behind the four planned endpoints
- `revision/reproduce_primary_signflip.py`: one-million-draw sign-flip tests (NumPy PCG64, endpoint seeds 20261911–20261914, plus-one Monte Carlo correction, Holm adjustment), checked against `revision/data/Primary_Signflip_1000000.csv`
- `revision/reproduce_ts.py`: original and expanded temperature-scaling Brier estimates with participant-bootstrap intervals
- `revision/reproduce_revision_summaries.py`: checks 65 rows of model-specific score changes, NLL floor checks, deferral results, stopping-rule diagnostics, temporal-gap contrasts and participant counts
- NLL clipping and expanded-sensitivity summaries, participant-level aggregates and the source tables for the revised supplementary analyses
- `revision/SHA256SUMS` for every file in `revision/`

## Results reproduced

- Temperature-scaling Brier contrast: Holm-adjusted p = 0.3594176406
- Other three planned endpoints: Holm-adjusted p = 0.000003999996 each
- The preserved 5,000-draw results are kept as a sensitivity analysis.

No classifier is trained by these scripts; they run on derived records.

## Other changes

- `LICENSE`: copyright holder name standardized to YeChan Jo
- `CITATION.cff` and `.zenodo.json`: version 1.1.0 metadata with both authors
- `.gitignore` added
- `.gitattributes` keeps `revision/` byte-identical to the Zenodo archive so `revision/SHA256SUMS` verifies on every platform
- `README.md` and `docs/` updated to state the current release status

## Data policy

The release does not redistribute UCI HAR or WISDM source observations.

- UCI HAR: https://doi.org/10.24432/C54S4K
- WISDM: https://doi.org/10.24432/C5HK59

## Zenodo

- This version: https://doi.org/10.5281/zenodo.24744555
- Previous version: https://doi.org/10.5281/zenodo.22874323
- All versions (concept DOI): https://doi.org/10.5281/zenodo.22874322
