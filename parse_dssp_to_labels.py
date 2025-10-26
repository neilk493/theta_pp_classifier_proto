# parse_dssp_to_labels.py
import argparse, pandas as pd

def parse_dssp(path):
    rows = []
    in_data = False
    with open(path, "r", errors="ignore") as fh:
        for ln in fh:
            if ln.startswith("  #  RESIDUE AA"):
                in_data = True; continue
            if not in_data or len(ln) < 18: continue
            try:
                chain = ln[11].strip() or ""
                resnum = ln[5:10].strip()
                ss = ln[16].strip()
                if not resnum: continue
                resi = int(''.join(c for c in resnum if (c.isdigit() or c == '-')).lstrip())
            except Exception:
                continue
            state = ss if ss else "C"
            if state not in list("HGIPEBTSC"): state = "C"
            rows.append((chain, resi, state))
    return pd.DataFrame(rows, columns=["chain","residue","state"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dssp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = parse_dssp(args.dssp)
    df.to_csv(args.out, index=False)
    print(f"[ok] Wrote {args.out} ({len(df)} rows)")

if __name__ == "__main__":
    main()
