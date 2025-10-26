# fit_theta_alphabet.py
import argparse, pandas as pd, numpy as np, pickle
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def load_windows(path):
    df = pd.read_csv(path)
    meta = ["chain","center_residue"]
    Xcols = [c for c in df.columns if c not in meta]
    return df[Xcols].values.astype(float)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows_csvs", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--out_prefix", default="models\\alphabet_k40")
    args = ap.parse_args()

    X = np.vstack([load_windows(p) for p in args.windows_csvs])
    scaler = StandardScaler().fit(X)
    km = KMeans(n_clusters=args.k, n_init=20, random_state=42).fit(scaler.transform(X))

    with open(f"{args.out_prefix}_scaler.pkl","wb") as f: pickle.dump(scaler,f)
    with open(f"{args.out_prefix}_kmeans.pkl","wb") as f: pickle.dump(km,f)
    print("[ok] saved", f"{args.out_prefix}_scaler.pkl", "and", f"{args.out_prefix}_kmeans.pkl")

if __name__ == "__main__":
    main()
