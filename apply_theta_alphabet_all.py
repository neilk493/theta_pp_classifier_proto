# apply_theta_alphabet_all.py
import argparse, csv, pickle
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--k_window", type=int, default=5)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--kmeans", required=True)
    args = ap.parse_args()

    with open(args.scaler,"rb") as f: scaler = pickle.load(f)
    with open(args.kmeans,"rb") as f: km = pickle.load(f)

    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]
            win = Path("out")/pid/f"theta_windows_k{args.k_window}_rms.csv"
            if not win.exists():
                print(f"[skip] missing {win}")
                continue
            W = pd.read_csv(win)
            meta = ["chain","center_residue"]
            feat_cols = [c for c in W.columns if c not in meta]
            Xs = scaler.transform(W[feat_cols].values.astype(float))
            labels = km.predict(Xs)
            out = W[meta].rename(columns={"center_residue":"residue"}).copy()
            out["letter_id"] = labels
            out = out.sort_values(["chain","residue"])
            out_path = Path("out")/pid/"letters.csv"
            out.to_csv(out_path, index=False)
            print(f"[ok] {pid}: wrote {out_path}")

if __name__ == "__main__":
    main()
