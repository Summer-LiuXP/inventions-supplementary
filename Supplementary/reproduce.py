"""Rebuild forecasts, diagnostics, and figures from the three sibling ETT files."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    environment = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        environment[key] = "1"
    environment.update(MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    for script in ("run_experiment.py", "run_adaptation_controls.py",
                   "run_component_sensitivity_analysis.py", "summarize_paired_uncertainty.py",
                   "run_irregular_drift_stress_test.py", "run_followup.py", "verify_temporal_protocol.py",
                   "run_validation_and_detection_checks.py"):
        subprocess.run([sys.executable, script], cwd=ROOT, env=environment, check=True)
