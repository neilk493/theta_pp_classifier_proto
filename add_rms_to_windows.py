# add_rms_to_windows.py
# Merge RMS from *_boxes_normals.csv onto theta windows by center residue.
# Handles normals files with res_i/res_j (peptide plane spans) by melting to per-residue rows.

import argparse, csv
from pathlib import Path
import pandas as pd
import numpy as np

RMS_COLUMN_CANDIDATES = ["rms", "RMS", "plane_rms", "box_rms"]

def find_rms_col(df):
    for c in RMS_COLUMN_CANDIDATES:
        if c in df.columns:
            return c
    raise SystemExit(f"No RMS column found. Present columns: {list(df.columns)}")

def melt_normals_to_per_residue(normals_path):
    N = pd.read_csv(normals_path)
    if "chain" not in N.columns:
        raise SystemExit(f"'chain' column not found in {normals_path}")
    rmscol = find_rms_col(N)

    # Case A: normals already per-residue
    for single in ["center_residue","residue","resi","res_index"]:
        if single in N.columns:
            out = N[["chain", single, rmscol]].rename(columns={single: "residue", rmscol: "rms"})
            return out

    # Case B: normals has res_i / res_j → melt to per-residue
    if "res_i" in N.columns and "res_j" in N.columns:
        Ni = N[["chain", "res_i", rmscol]].rename(columns={"res_i": "residue", rmscol: "rms"})
        Nj = N[["chain", "res_j", rmscol]].rename(columns={"res_j": "residue", rmscol: "rms"})
        out = pd.concat([Ni, Nj], ignore_index=True)
        # Drop NaNs and enforce int residue indices if possible
        out = out.dropna(subset=["residue"]).copy()
        try:
            out["residue"] = out["residue"].astype(int)
        except Exception:
            # leave as-is if insertion codes make int casting unsafe
            pass
        return out

    raise SystemExit(
        f"No usable residue columns in {normals_path}. "
        f"Expected one of [center_residue,residue,resi,res_index] or a pair [res_i,res_j]. "
        f"Columns present: {list(N.columns)}"
    )

def summarize_rms_per_residue(Nres):
    # Nres: columns [chain, residue, rms]
    g = (Nres.groupby(["chain","residue"])["rms"]
              .agg(rms_mean="mean", rms_std="std", rms_max="max", rms_min="min")
              .reset_index())
    # guard: std can be NaN for singletons; fill later
    return g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True,
                    help="CSV with id,pdb,angles_csv,normals_csv (paths relative to this repo)")
    ap.add_argument("--k_window", type=int, default=5)
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    required_cols = {"id","normals_csv"}
    if not required_cols.issubset(set(manifest.columns)):
        raise SystemExit(f"Manifest must have columns: {required_cols}. Found: {list(manifest.columns)}")

    for _, row in manifest.iterrows():
        pid = str(row["id"])
        normals_path = Path(str(row["normals_csv"]))
        win_path = Path("out")/pid/f"theta_windows_k{args.k_window}.csv"
        out_path = Path("out")/pid/f"theta_windows_k{args.k_window}_rms.csv"

        if not win_path.exists():
            print(f"[skip] {pid}: missing {win_path}")
            continue
        if not normals_path.exists():
            print(f"[skip] {pid}: missing normals file {normals_path}")
            continue

        # Load windows: must include chain, center_residue
        W = pd.read_csv(win_path)
        for col in ["chain","center_residue"]:
            if col not in W.columns:
                raise SystemExit(f"{win_path} must contain '{col}' column. Found: {list(W.columns)}")

        # Build per-residue RMS summary from normals
        Nres = melt_normals_to_per_residue(normals_path)
        G = summarize_rms_per_residue(Nres)

        # Merge onto windows by (chain, center_residue==residue)
        M = W.merge(G, left_on=["chain","center_residue"], right_on=["chain","residue"], how="left")
        M = M.drop(columns=["residue"])

        # Fill any missing RMS stats with medians so k-means/standardization won’t break
        for c in ["rms_mean","rms_std","rms_max","rms_min"]:
            if c not in M.columns:
                M[c] = np.nan
            if M[c].isna().all():
                # nothing to compute a median from → use 0 for std, global median 0.5 for means/max/min
                M[c] = 0.0 if c == "rms_std" else 0.5
            else:
                if c == "rms_std":
                    M[c] = M[c].fillna(0.0)
                else:
                    M[c] = M[c].fillna(M[c].median())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        M.to_csv(out_path, index=False)
        print(f"[ok] {pid}: wrote {out_path} (rows={len(M)})")

if __name__ == "__main__":
    main()
