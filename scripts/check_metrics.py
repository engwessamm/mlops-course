"""Quality gate: fail (exit code 1) if metrics are below minimums.

    python scripts/check_metrics.py --min-f1 0.90 --min-accuracy 0.90
"""
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--metrics", default="metrics.json")
parser.add_argument("--min-f1", type=float, required=True)
parser.add_argument("--min-accuracy", type=float, default=None)
args = parser.parse_args()

with open(args.metrics, encoding="utf-8") as f:
    data = json.load(f)

f1 = data["f1_macro"]
f1_ok = f1 >= args.min_f1
print(f"[{'PASS' if f1_ok else 'FAIL'}] f1_macro={f1:.4f}  required >= {args.min_f1}")

acc_ok = True
if args.min_accuracy is not None:
    accuracy = data["accuracy"]
    acc_ok = accuracy >= args.min_accuracy
    print(f"[{'PASS' if acc_ok else 'FAIL'}] accuracy={accuracy:.4f}  required >= {args.min_accuracy}")

sys.exit(0 if (f1_ok and acc_ok) else 1)