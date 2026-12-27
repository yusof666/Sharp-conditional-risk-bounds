# Study 2. Pilot tests, transfer and discussion threads

Run python -B study2/verify_bundle.py from the repository root with Python 3.12 and NumPy 2.2.6. This checks the fitted policies and threshold certificates, repeats the paired passage comparisons and computes the outcomes in the historical and later collections. The optional linear program search in finite.py uses SciPy. The verification script checks existing certificates without a solver.

The directories ijar01 and ijar02 contain the shared mathematical routines and the second study. The script ijar02/check_split.py checks the common-function calculation. The script ijar02/related/check.py verifies separate functions for the possible pilot counts. The pilots use 30 of 60 historical batches and 20 of 40 later batches. The corresponding release thresholds are 23 and 16.

The stress test reads stored perturbations. Its original specification is retained for the integrity check. The full-text and model-dependent data acquisition stage is outside the scope of this numerical replay.
