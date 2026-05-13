"""
run_all.py - Run the complete pipeline in one go
Usage: python run_all.py
"""

import subprocess
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))

scripts = [
    os.path.join(BASE, "scripts", "generate_dataset.py"),
    os.path.join(BASE, "scripts", "step2_preprocessing.py"),
    os.path.join(BASE, "scripts", "step3_feature_extraction.py"),
    os.path.join(BASE, "scripts", "step4_algorithm.py"),
    os.path.join(BASE, "scripts", "step5_evaluation.py"),
    os.path.join(BASE, "scripts", "step6_demo.py"),
]

print("=" * 56)
print("  Waste Bin Fill Level Monitoring - Full Pipeline")
print("=" * 56 + "\n")

for script in scripts:
    name = os.path.basename(script)
    print(f"Running {name} ...")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\n  ERROR in {name}. Stopping.")
        sys.exit(1)
    print()

print("=" * 56)
print("  ALL STEPS COMPLETE!")
print("  Check output/results/ folder for all output images.")
print("=" * 56)
