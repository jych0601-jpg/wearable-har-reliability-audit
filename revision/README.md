# Wearable HAR Reliability Audit v1.1.0

Reproducibility materials for *Evaluation protocol and the apparent benefit of temperature scaling for unseen users in wearable activity recognition*, by YeChan Jo and Jhonghyun An, Gachon University.

The release covers UCI HAR and WISDM. It includes derived metrics for 30 and 50 participants respectively. The primary analysis averages the four model differences within each participant and weights the two datasets equally. The million-draw sign-flip analysis yields Holm-adjusted p = 0.3594176406 for the temperature-scaling Brier contrast and 0.000003999996 for each of the other three planned endpoints. The preserved 5,000-draw results are reported as a sensitivity analysis.

## Reproduce the analyses

Run the following commands from the directory containing this README. Python 3 and NumPy are required.

```sh
python -m pip install -r requirements.txt
python reproduce_primary_signflip.py
python reproduce_ts.py
python reproduce_revision_summaries.py
```

The first script rebuilds the four sign-flip tests from the 320 endpoint-by-participant differences in `data/Primary_Participant_Inputs.csv` and checks the result against `data/Primary_Signflip_1000000.csv`. It uses NumPy PCG64 and endpoint seeds 20261911 through 20261914, applies the plus-one Monte Carlo correction and then adjusts across the four endpoints with Holm's method.

The second script calculates the eight original and expanded temperature-scaling Brier estimates, with pointwise participant-bootstrap intervals. It writes `reproduced_ts.csv` and `reproduction_check.json` in the working directory. The third verifies 65 rows across the model-specific score changes, NLL floor checks, deferral results, stopping-rule diagnostics, temporal-gap contrasts and participant counts. Each script runs on derived records without training a classifier.

The model and seed populations are identified in the tables. Supplementary Table S8 uses separate timing contrasts for logistic regression, histogram gradient boosting and random forest. Some source tables retain earlier diagnostic columns for provenance. The revised study withdraws the prediction-set analysis.

The previous public release is [v1.0.1](https://doi.org/10.5281/zenodo.22874323). Its primary result files document 5,000 sign flips. The million-draw results in v1.1.0 are a new computation from preserved participant differences.
