"""Play the users: send reviews from a CSV file to the API.

    python scripts/send_traffic.py data/reviews.csv --n 300
    python scripts/send_traffic.py data/reviews_new.csv --n 300
"""
import argparse
import json
import urllib.request

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--url", default="http://localhost:8000/predict")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

texts = pd.read_csv(args.csv)["text"].sample(args.n, random_state=args.seed)
counts: dict[str, int] = {}
for text in texts:
    req = urllib.request.Request(args.url, data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        label = json.load(r)["label"]
    counts[label] = counts.get(label, 0) + 1

print(f"sent {args.n} reviews from {args.csv}")
for label, c in sorted(counts.items()):
    print(f"  {label:9s} {c:4d}  ({c / args.n:.0%})")
