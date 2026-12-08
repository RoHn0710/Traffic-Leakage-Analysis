"""
run_all.py — single entry point for the whole project.

Runs the full analysis, all validation checks, baseline
comparison, calibration analysis, and decision-support training in
order, then launches the dashboard. Run with:

    python run_all.py

(Make sure your venv is activated first, same as always.)
"""

import subprocess
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable  # uses whichever python is running this file (your venv's python)

# --- Prevent Streamlit's first-run "welcome, enter your email" prompt from
#     silently hanging the dashboard step. Without this, `streamlit run`
#     pauses waiting for Enter in the terminal (not the browser), which
#     looks identical to the server just not starting -> browser shows
#     "failed to connect" forever. This writes the same file the prompt
#     would create anyway, so it's skipped every time, on any machine. ---
streamlit_dir = os.path.join(os.path.expanduser('~'), '.streamlit')
os.makedirs(streamlit_dir, exist_ok=True)
credentials_path = os.path.join(streamlit_dir, 'credentials.toml')
if not os.path.exists(credentials_path):
    with open(credentials_path, 'w') as f:
        f.write('[general]\nemail = ""\n')
    print(f'(First-time setup: wrote {credentials_path} to skip the Streamlit email prompt)')

STEPS = [
    ("Running composite-score + derived-cause analysis...", "leakage_analysis.py"),
    ("Running feature decomposition (Priority 1: which features actually carry signal)...", "feature_decomposition.py"),
    ("Running baseline model comparison...", "baseline_comparison.py"),
    ("Running 5-fold cross-validation (Model A/B + baselines)...", "kfold_validation.py"),
    ("Running robustness check on Model B's top feature...", "robustness_check.py"),
    ("Running temporal + grouped-by-road validation (Priority 2)...", "temporal_and_group_validation.py"),
    ("Running direct-tree vs. surrogate-tree comparison (Priority 2)...", "direct_tree_comparison.py"),
    ("Running significance test + k-fold on final decision-support model...", "kfold_decision_support.py"),
    ("Running calibration analysis, incl. deployed model + recalibration (Priority 4)...", "calibration_analysis.py"),
    ("Training final model + extracting decision rules...", "decision_support.py"),
]

for message, script in STEPS:
    script_path = os.path.join(BASE, script)
    if not os.path.exists(script_path):
        print(f"\n{'=' * 70}\nSKIPPING: {script} not found in {BASE}\n"
              f"(Add it to your project folder to include this step.)\n{'=' * 70}")
        continue
    print(f"\n{'=' * 70}\n{message}\n{'=' * 70}")
    result = subprocess.run([PYTHON, script_path], cwd=BASE)
    if result.returncode != 0:
        print(f"\n{script} failed (exit code {result.returncode}). Stopping.")
        sys.exit(result.returncode)

print(f"\n{'=' * 70}\nAll models trained. Launching dashboard...\n{'=' * 70}")
print("Once you see 'You can now view your Streamlit app in your browser' below,")
print("a tab should open automatically at http://localhost:8501 (open it yourself if not).")
print("Press Ctrl+C in this terminal to stop the dashboard.\n")

subprocess.run([PYTHON, "-m", "streamlit", "run", os.path.join(BASE, "dashboard.py")], cwd=BASE)
