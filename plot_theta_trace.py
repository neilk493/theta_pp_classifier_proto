
#!/usr/bin/env python3
import argparse, pandas as pd, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser(description="Quick plot: theta trace with cluster labels")
    ap.add_argument("--theta_csv", required=True, help="out/theta_per_res.csv")
    ap.add_argument("--labels_csv", required=True, help="out/windows_with_labels_k*.csv")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    th = pd.read_csv(args.theta_csv)
    lb = pd.read_csv(args.labels_csv)

    df = th.merge(lb, left_on=["chain","residue"], right_on=["chain","center_residue"], how="left")
    df = df.sort_values(["chain","residue"])

    # One plot per chain
    for ch, grp in df.groupby("chain"):
        x = grp["residue"].values
        y = grp["theta_pp_deg"].values
        c = grp["cluster_id"].values
        # Normalize cluster IDs for colormap
        cmin, cmax = np.nanmin(c), np.nanmax(c)
        norm = (c - cmin) / (cmax - cmin + 1e-9)
        plt.figure(figsize=(12, 3.5))
        plt.scatter(x, y, c=norm, cmap="viridis", s=18)
        plt.plot(x, y, linewidth=0.8, alpha=0.4)
        plt.axhline(0, color="k", linewidth=0.6, alpha=0.4)
        plt.ylabel("theta_pp (deg)")
        plt.xlabel("Residue index")
        plt.title(f"Theta trace with cluster colors — chain {ch or 'blank'}")
        plt.tight_layout()
        out_path = outdir / f"theta_trace_{ch or 'blank'}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[ok] Wrote {out_path}")

if __name__ == "__main__":
    main()
