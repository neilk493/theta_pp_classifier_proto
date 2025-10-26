# build_emissions_from_dssp_parents.py
import argparse, pandas as pd, numpy as np
from collections import defaultdict
from pathlib import Path

PARENT_MAP = {
    "H":"HELIX","G":"HELIX","I":"HELIX","P":"HELIX",
    "E":"SHEET","B":"SHEET",
    "T":"LOOP","S":"LOOP","C":"LOOP"
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--letters_combined", required=True)   # merged letters for all proteins
    ap.add_argument("--labels_combined", required=True)    # all_dssp_labels.csv
    ap.add_argument("--states", nargs="+", default=["HELIX","SHEET","LOOP"])
    ap.add_argument("--smoothing", type=float, default=1.0)
    ap.add_argument("--reweight", action="store_true", help="inverse-frequency weighting per class")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    L = pd.read_csv(args.letters_combined)   # expect id,chain,residue,letter_id OR chain,residue,letter_id
    if "id" not in L.columns:
        # add unknown id; fine for merge as long as per-protein residue numbers don’t collide
        L["id"] = "X"
    Y = pd.read_csv(args.labels_combined)    # id,chain,residue,state
    Y["parent"] = Y["state"].map(PARENT_MAP).fillna("LOOP")

    df = L.merge(Y[["id","chain","residue","parent"]], on=["id","chain","residue"], how="inner")
    letters = sorted(df["letter_id"].unique())
    states = args.states

    # class weights (inverse frequency)
    w = {}
    if args.reweight:
        counts = df["parent"].value_counts().to_dict()
        tot = sum(counts.values())
        for s in states:
            w[s] = tot / (counts.get(s,1)*len(states))
    else:
        for s in states: w[s]=1.0

    counts = defaultdict(lambda: defaultdict(float))
    totals = defaultdict(float)
    for _, r in df.iterrows():
        s = r["parent"]; l = int(r["letter_id"])
        if s not in states: continue
        counts[s][l] += w[s]
        totals[s] += w[s]

    rows = []
    for s in states:
        denom = totals[s] + args.smoothing * (len(letters) if letters else 1)
        for l in letters:
            num = counts[s][l] + args.smoothing
            p = num / (denom if denom > 0 else 1e-9)
            rows.append({"state": s, "letter_id": l, "log_score": float(np.log(p))})

    pd.DataFrame(rows).sort_values(["state","letter_id"]).to_csv(args.out, index=False)
    print(f"[ok] Wrote {args.out} (states={len(states)}, letters={len(letters)})")

if __name__ == "__main__":
    main()
