
#!/usr/bin/env python3
import argparse, pandas as pd, numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def main():
    ap = argparse.ArgumentParser(description="Cluster theta windows to create a structural alphabet")
    ap.add_argument("--windows_csv", required=True)
    ap.add_argument("--k", type=int, default=30, help="number of clusters (default 30)")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.windows_csv)
    meta_cols = ["chain","center_residue"]
    X_cols = [c for c in df.columns if c not in meta_cols]
    X = df[X_cols].values.astype(float)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(n_clusters=args.k, n_init=20, random_state=args.random_state)
    labels = km.fit_predict(Xs)

    out_df = df[meta_cols].copy()
    out_df["cluster_id"] = labels
    out_path = outdir / f"windows_with_labels_k{args.k}.csv"
    out_df.to_csv(out_path, index=False)

    # cluster summary: means and stds in original space for interpretability
    df_lab = df.copy(); df_lab["cluster_id"] = labels
    rows = []
    for cid, grp in df_lab.groupby("cluster_id"):
        rows.append({
            "cluster_id": int(cid),
            "n_windows": int(len(grp)),
            "theta_mean_mean": float(grp["theta_mean"].mean() if "theta_mean" in grp else np.nan),
            "theta_std_mean": float(grp["theta_std"].mean() if "theta_std" in grp else np.nan),
            "dtheta_mean_abs_mean": float(grp["dtheta_mean_abs"].mean() if "dtheta_mean_abs" in grp else np.nan),
        })
    summary_path = outdir / f"cluster_summary_k{args.k}.csv"
    pd.DataFrame(rows).sort_values("cluster_id").to_csv(summary_path, index=False)

    print(f"[ok] Wrote {out_path}")
    print(f"[ok] Wrote {summary_path}")

if __name__ == "__main__":
    main()
