# merge_letters_all.py
import argparse, csv
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--combined_out", default="all_letters.csv")
    args = ap.parse_args()

    rows = []
    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]
            f = Path("out")/pid/"letters.csv"
            if not f.exists(): 
                print(f"[skip] {f} missing"); 
                continue
            df = pd.read_csv(f); df["id"]=pid
            rows.append(df)
    pd.concat(rows, ignore_index=True).to_csv(args.combined_out, index=False)
    print(f"[ok] wrote {args.combined_out}")

if __name__ == "__main__":
    main()
