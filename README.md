# Sparse Calibration Transfer — numerical materials

This repository contains the simulation code and numerical results for
*Sparse Calibration Transfer in Symmetry-Projected Interferometry:
Context Coverage, Conditional Bounds, and Coherent Counterexamples*.

## Reproduce the studies

From the repository root, install the pinned dependencies and run:

```sh
python -m pip install -r requirements.txt
python reproduce_all.py
```

The study folders contain the source scripts, trial-level results, summaries,
and verification reports. See [README.txt](README.txt) for the experiment
inventory and Python versions. The results are simulations.

The signed-transfer trial log is stored as
[representative_transfer/signed_trials.csv.gz](representative_transfer/signed_trials.csv.gz).
Decompress it with `gzip -dk representative_transfer/signed_trials.csv.gz`,
or regenerate the original CSV with `python reproduce_all.py`.
The entry for this trial log in [SHA256.json](SHA256.json) is the checksum of
the decompressed CSV. All other checksums refer to the files as stored.

## Physical Review A revision

The representative_transfer/review_baselines.py script adds the matched-budget
direct probe baselines, inferred-cap study, and contrast stress test. It generates
review_baselines_summary.csv and review_figure.pdf next to the script. The figure
uses the archived mismatch trials from signed_summary.csv.
