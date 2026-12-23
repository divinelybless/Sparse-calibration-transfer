SUPPLEMENTARY NUMERICAL MATERIALS — SUBMISSION COPY

Upload this ZIP as one supplementary-material file.
There is no manuscript, bibliography or author correspondence in this archive.

Contents:
- context_studies: current controlled-branch/all-anchor code, trial results,
  summaries, generated tables and numerical verification reports.
- coherent_composition CSVs and script: archived composition experiment.
- sparse_anchor CSVs and script: historical nearest-anchor experiment.
- rerun_coherent_composition and rerun_sparse_anchor: separate rerun code
  and outputs used to verify the archived numerical records.
- new_checks: matrix and interval endpoint checks and historical circuit data.
- REPRODUCTION_CURRENT.json: previously recorded environment/comparisons.

The subfolders above are required by the existing reproduction scripts.
Historical experiments are included for reproducibility and must not be
interpreted as the current all-anchor experiment.

To reproduce, use a working copy of this folder:
  python -m pip install -r requirements.txt
  python reproduce_all.py

The full rerun regenerates outputs in the working copy, checks matrix and
interval identities, and compares archived trial/summary rows with reruns.
No numerical results were changed when preparing this submission copy.
All results are simulations; these files do not establish hardware validity.

SHA256.json records hashes of the distributed files.

The matched calibration comparison is in representative_transfer/. The Python
script regenerates the paired trial and summary CSVs from seed 20261223.
Both designs use 1,200,000 simulated probe shots and share the same 18
unmeasured B targets. The archive reports compatibility, simultaneous
coverage and performance at the illustrative bias tolerance.

The expanded matched-shot study is in representative_transfer/compare_signed_transfer.py.
It produces signed_summary.csv, signed_trials.csv and signed_transfer.pdf.
The study uses the same equal-budget allocations with both representatives
scored, an affine baseline, three input states and a probe mismatch stress test.
Run reproduce_all.py with the pinned requirements. A full rerun took about
6 seconds in the verification environment (Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, Matplotlib 3.10.8). Runtime depends on the machine.
