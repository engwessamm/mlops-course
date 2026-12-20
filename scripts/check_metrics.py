"""Quality gate: fail (exit code 1) if the model is worse than the minimum.

    python scripts/check_metrics.py --min-f1 0.90
"""
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--metrics", default="metrics.json")
parser.add_argument("--min-f1", type=float, required=True)
args = parser.parse_args()

with open(args.metrics) as f:
    f1 = json.load(f)["f1_macro"]

status = "PASS" if f1 >= args.min_f1 else "FAIL"
print(f"[{status}] f1_macro={f1:.4f}  required >= {args.min_f1}")
sys.exit(0 if status == "PASS" else 1)