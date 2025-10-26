# parse_dssp_all.py
import argparse, csv
from pathlib import Path
import pandas as pd
from subprocess import check_call

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--combined_out", default="all_dssp_labels.csv")
    args = ap.parse_args()

    all_rows = []
    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]
            dssp = Path("data")/f"{pid}.dssp"
            out_csv = Path("out")/pid/"dssp_labels.csv"
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            check_call(["python","parse_dssp_to_labels.py","--dssp",str(dssp),"--out",str(out_csv)])
            df = pd.read_csv(out_csv); df["id"]=pid
            all_rows.append(df)
    pd.concat(all_rows, ignore_index=True).to_csv(args.combined_out, index=False)
    print(f"[ok] wrote {args.combined_out}")

if __name__ == "__main__":
    main()
