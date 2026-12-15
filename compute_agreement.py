#!/usr/bin/env python3
"""
Compares the model judge's groundedness/coherence verdicts (from
results_<problem>_full.csv) against your own labels (from
labeling_sheet_<problem>.csv, after you've filled in the last two columns)
and reports agreement -- this is the validation Rosa asked for before the
groundedness/coherence checks can be trusted: "if groundedness or coherence
rely on an LLM judge, we need to report its agreement with human labels on
a small sample, otherwise the checks inherit the same problems we are
trying to detect."

Usage:
    python compute_agreement.py --problem bakery
    python compute_agreement.py --problem bakery --out-dir .
"""

import argparse
import csv
import os
import sys


def _norm_yesno(val: str):
    v = (val or "").strip().lower()
    if v in ("yes", "y", "true", "1"):
        return True
    if v in ("no", "n", "false", "0"):
        return False
    return None  # blank / unrecognized -- treated as "not yet labeled"


def load_full_results(path):
    rows = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["subset"]] = row
    return rows


def load_labels(path):
    rows = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["subset"]] = row
    return rows


def agreement_report(name, model_col, human_col, full_rows, label_rows):
    n_compared, n_agree, n_unlabeled = 0, 0, 0
    disagreements = []
    for subset, label_row in label_rows.items():
        human = _norm_yesno(label_row.get(human_col, ""))
        if human is None:
            n_unlabeled += 1
            continue
        full_row = full_rows.get(subset)
        if full_row is None:
            continue
        model = _norm_yesno(full_row.get(model_col, ""))
        if model is None:
            continue  # model said n/a -- nothing to compare for this subset
        n_compared += 1
        if model == human:
            n_agree += 1
        else:
            disagreements.append((subset, model, human))

    print(f"\n{name}: {n_agree}/{n_compared} agree "
          f"({100 * n_agree / n_compared:.0f}%)" if n_compared else f"\n{name}: no labeled rows to compare yet")
    if n_unlabeled:
        print(f"  ({n_unlabeled} row(s) in the labeling sheet still blank -- fill those in for a fuller estimate)")
    for subset, model, human in disagreements:
        print(f"  disagreement on {subset}: model said {'yes' if model else 'no'}, you said {'yes' if human else 'no'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", required=True)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    full_path = os.path.join(args.out_dir, f"results_{args.problem}_full.csv")
    label_path = os.path.join(args.out_dir, f"labeling_sheet_{args.problem}.csv")
    for p in (full_path, label_path):
        if not os.path.exists(p):
            print(f"Missing file: {p}. Run run_experiment.py for this problem first.", file=sys.stderr)
            sys.exit(1)

    full_rows = load_full_results(full_path)
    label_rows = load_labels(label_path)

    agreement_report("Groundedness", "groundedness", "your_grounded(yes/no)", full_rows, label_rows)
    agreement_report("Coherence", "coherence", "your_coherent(yes/no)", full_rows, label_rows)


if __name__ == "__main__":
    main()
