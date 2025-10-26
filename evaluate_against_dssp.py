#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

def main():
    ap = argparse.ArgumentParser(description="Evaluate HSMM predictions vs DSSP labels")
    ap.add_argument("--pred", required=True, help="out_hsmm/per_residue_labels.csv")
    ap.add_argument("--truth", required=True, help="dssp_labels.csv")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load
    P = pd.read_csv(args.pred)   # columns: chain,residue,state (predicted)
    T = pd.read_csv(args.truth)  # columns: chain,residue,state (DSSP truth)

    # Join on chain+residue
    df = T.merge(P, on=["chain","residue"], how="inner", suffixes=("_true","_pred"))
    df = df.dropna(subset=["state_true","state_pred"])
    if df.empty:
        raise SystemExit("No overlap between pred and truth. Check chain IDs and residue numbers in both files.")

    labels = sorted(set(df["state_true"]) | set(df["state_pred"]))
    y_true = df["state_true"].tolist()
    y_pred = df["state_pred"].tolist()

    # Metrics
    rep = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Save
    with open(outdir / "metrics.txt", "w") as fh:
        fh.write("Per-residue classification metrics vs DSSP\n\n")
        fh.write(rep)

    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    cm_df.to_csv(outdir / "confusion_matrix.csv", index=False)

    print(f"[ok] Wrote {outdir/'metrics.txt'}")
    print(f"[ok] Wrote {outdir/'confusion_matrix.csv'}")

if __name__ == "__main__":
    main()
