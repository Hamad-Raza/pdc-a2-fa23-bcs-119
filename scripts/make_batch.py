"""Generate a practice batch exclusively from your personal training split."""
import argparse
import csv
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/practice_batch.csv"))
    parser.add_argument("--rows", type=int, default=1000)
    args = parser.parse_args()
    ids = args.train.read_text().splitlines()
    if not 0 < args.rows <= len(ids):
        parser.error("--rows must be positive and no larger than the training split")
    if args.output.exists():
        parser.error("Output already exists; choose a new practice batch filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "label"])
        writer.writerows((image_id, image_id.split("/")[0]) for image_id in random.Random(119).sample(ids, args.rows))
    print(f"Wrote {args.rows} training-only rows to {args.output}. No Git push was performed.")


if __name__ == "__main__":
    main()
