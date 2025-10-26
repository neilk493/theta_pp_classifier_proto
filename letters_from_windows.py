
#!/usr/bin/env python3
import argparse, pandas as pd
from pathlib import Path
def main():
    ap = argparse.ArgumentParser(description="Convert windows_with_labels_k*.csv to letters.csv")
    ap.add_argument("--windows_csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.windows_csv)
    need = ["chain","center_residue","cluster_id"]
    missing = [c for c in need if c not in df.columns]
    if missing: raise SystemExit(f"Missing columns: {missing}")
    out = df.rename(columns={"center_residue":"residue","cluster_id":"letter_id"})[["chain","residue","letter_id"]]
    out = out.sort_values(["chain","residue"]).reset_index(drop=True)
    out.to_csv(args.out, index=False)
    print(f"[ok] Wrote {args.out} ({len(out)} rows)")
if __name__ == "__main__":
    main()
