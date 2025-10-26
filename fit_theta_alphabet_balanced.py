# fit_theta_alphabet_balanced.py
import argparse, csv, pickle
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from collections import defaultdict

# Map DSSP states to coarse parents for balancing
PARENT_MAP = {
    "H":"HELIX","G":"HELIX","I":"HELIX","P":"HELIX",
    "E":"SHEET","B":"SHEET",
    "T":"LOOP","S":"LOOP","C":"LOOP"
}

def load_parent_labels(pid: str) -> pd.DataFrame:
    dssp = pd.read_csv(Path("out")/pid/"dssp_labels.csv")
    dssp["parent"] = dssp["state"].map(PARENT_MAP).fillna("LOOP")
    return dssp[["chain","residue","parent"]]

def get_numeric_feature_cols(df: pd.DataFrame):
    # Drop obvious meta columns; keep only numeric features (theta window features + RMS stats)
    meta = {"chain", "center_residue", "parent", "id", "residue"}
    candidate_cols = [c for c in df.columns if c not in meta]
    numeric_cols = df[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise SystemExit(f"No numeric feature columns found. Columns present: {list(df.columns)}")
    return numeric_cols

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--k_window", type=int, default=5)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--samples_per_parent", type=int, default=4000)
    ap.add_argument("--out_prefix", default="alphabet_k60_rms_bal")
    args = ap.parse_args()

    # Collect balanced windows by parent class
    buckets = defaultdict(list)
    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]
            win = Path("out")/pid/f"theta_windows_k{args.k_window}_rms.csv"
            if not win.exists():
                print(f"[skip] missing {win}")
                continue

            # Windows: chain, center_residue, theta/window features, rms_mean/std/max/min
            W = pd.read_csv(win)

            # DSSP → parents: HELIX / SHEET / LOOP
            L = load_parent_labels(pid)

            # Join and keep rows that have DSSP parents
            M = W.merge(L, left_on=["chain","center_residue"], right_on=["chain","residue"], how="inner")
            M = M.drop(columns=["residue"])

            for p in ("HELIX", "SHEET", "LOOP"):
                sub = M[M["parent"] == p]
                if len(sub):
                    buckets[p].append(sub)

    # Concatenate and sample to balance the training set
    samples = []
    for p in ("HELIX", "SHEET", "LOOP"):
        if not buckets[p]:
            print(f"[warn] no windows for parent {p}")
            continue
        Xp = pd.concat(buckets[p], ignore_index=True)
        if len(Xp) > args.samples_per_parent:
            Xp = Xp.sample(args.samples_per_parent, random_state=42)
        Xp["parent"] = p
        samples.append(Xp)

    if not samples:
        raise SystemExit("No training windows collected. Did you create theta_windows_k5_rms.csv and dssp_labels.csv for your IDs?")

    Xall = pd.concat(samples, ignore_index=True)

    # Select only numeric feature columns (θ features + RMS summaries)
    feat_cols = get_numeric_feature_cols(Xall)
    X = Xall[feat_cols].values.astype(float)

    # Scale + KMeans
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    if Xs.shape[0] < args.k:
        raise SystemExit(f"Not enough samples ({Xs.shape[0]}) for k={args.k}. Reduce --k or increase data.")

    km = KMeans(n_clusters=args.k, n_init=20, random_state=42).fit(Xs)

    with open(f"{args.out_prefix}_scaler.pkl","wb") as f:
        pickle.dump(scaler, f)
    with open(f"{args.out_prefix}_kmeans.pkl","wb") as f:
        pickle.dump(km, f)

    print(f"[ok] saved {args.out_prefix}_scaler.pkl and {args.out_prefix}_kmeans.pkl")
    print(f"[info] training windows: {Xs.shape[0]}, features: {Xs.shape[1]}")
    print(f"[info] parents balance: HELIX={sum(len(b) for b in buckets['HELIX']) if 'HELIX' in buckets else 0}, "
          f"SHEET={sum(len(b) for b in buckets['SHEET']) if 'SHEET' in buckets else 0}, "
          f"LOOP={sum(len(b) for b in buckets['LOOP']) if 'LOOP' in buckets else 0}")

if __name__ == "__main__":
    main()
