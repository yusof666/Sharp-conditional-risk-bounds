# Study 1. Conditional risk and held-out question answering

Run python -B study1/verify_bundle.py from the repository root with Python 3.12 and NumPy 2.2.6. The script checks input hashes, independently verifies the support polygons and their attaining histories, and repeats the paired resampling comparisons on new RACE and Cosmos QA passages.

The optional --brute argument regenerates the small-grid reference tables. The optional --full argument runs the additional calibration, endpoint and sensitivity checks. Output files are created in check/ and results/.

The inputs in fresh/results use dense ranks, Boolean change indicators, passage groups and ternary marks. The question and option text is excluded. The ordinals and marks have separate checksums. The study can be reproduced from these observations without rerunning model inference.
