
#!/usr/bin/env python3
import argparse, pandas as pd, numpy as np
from pathlib import Path

def build_theta_per_res(angles_csv: Path):
    df = pd.read_csv(angles_csv)
    # Expect columns: res_i_A, res_j_A, res_i_B, res_j_B, angle_signed_deg, dihedral_deg, chain
    # Define residue r = res_j_A (junction between planes A and B)
    keep_cols = ["chain","res_i_A","res_j_A","res_i_B","res_j_B","angle_signed_deg","dihedral_deg"]
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in angles CSV: {missing}")
    df = df.copy()
    df["residue"] = df["res_j_A"]
    df["theta_pp_deg"] = df["angle_signed_deg"]
    df["dihedral_deg"] = df["dihedral_deg"]
    # Basic cleanup and sorting
    df = df[["chain","residue","theta_pp_deg","dihedral_deg","res_i_A","res_j_A","res_i_B","res_j_B"]].dropna()
    df = df.sort_values(["chain","residue"]).reset_index(drop=True)
    # Drop duplicates per chain/residue (keep first)
    df = df.drop_duplicates(subset=["chain","residue"], keep="first")
    return df

def attach_quality_from_normals(theta_df: pd.DataFrame, normals_csv: Path):
    # normals has per-link i->j plane rms; we map a residue to two links: (r-1->r) and (r->r+1)
    nd = pd.read_csv(normals_csv)
    need = ["chain","res_i","res_j","rms"]
    missing = [c for c in need if c not in nd.columns]
    if missing:
        # try lowercase headers fallbacks
        nd_cols = {c.lower(): c for c in nd.columns}
        map_back = {}
        for c in need:
            if c in nd.columns:
                map_back[c] = c
            elif c in nd_cols:
                map_back[c] = nd_cols[c]
        missing2 = [c for c in need if c not in map_back]
        if missing2:
            raise ValueError(f"Missing columns in normals CSV: {missing2}")
        nd = nd.rename(columns={map_back[c]: c for c in need})
    nd = nd.copy()
    nd["res_i"] = nd["res_i"].astype(int)
    nd["res_j"] = nd["res_j"].astype(int)
    # For each residue r, collect rms for links (r-1->r) and (r->r+1)
    # Build lookup dicts keyed by (chain,res_i,res_j)
    link_rms = {(row["chain"], int(row["res_i"]), int(row["res_j"])): float(row["rms"])
                for _, row in nd.iterrows()}
    rms_prev = []
    rms_next = []
    for _, row in theta_df.iterrows():
        ch = row["chain"]; r = int(row["residue"])
        rms_p = link_rms.get((ch, r-1, r), np.nan)
        rms_n = link_rms.get((ch, r, r+1), np.nan)
        rms_prev.append(rms_p)
        rms_next.append(rms_n)
    theta_df = theta_df.copy()
    theta_df["rms_prev"] = rms_prev
    theta_df["rms_next"] = rms_next
    theta_df["rms_window_max"] = np.nanmax(np.vstack([theta_df["rms_prev"].values,
                                                      theta_df["rms_next"].values]), axis=0)
    theta_df["rms_window_mean"] = np.nanmean(np.vstack([theta_df["rms_prev"].values,
                                                        theta_df["rms_next"].values]), axis=0)
    return theta_df

def make_windows(theta_df: pd.DataFrame, k: int):
    assert k % 2 == 1 and k >= 3, "k must be odd and >=3"
    m = (k-1)//2
    # group by chain; build windows centered at residue r where full neighborhood exists
    rows = []
    for ch, grp in theta_df.groupby("chain"):
        res = grp["residue"].astype(int).values
        the = grp["theta_pp_deg"].values
        dih = grp["dihedral_deg"].values
        rmsm = grp["rms_window_mean"].values
        # simple contiguous assumption; if gaps, only keep windows that exist
        idx_by_res = {int(r): i for i, r in enumerate(res)}
        for r in res:
            ok = True
            take_idxs = []
            for t in range(-m, m+1):
                rr = int(r + t)
                if rr not in idx_by_res:
                    ok = False; break
                take_idxs.append(idx_by_res[rr])
            if not ok:
                continue
            sub_the = the[take_idxs]
            sub_dih = dih[take_idxs]
            # basic derived features
            d1 = np.diff(sub_the)              # length k-1
            d2 = np.diff(d1) if len(d1)>1 else np.array([])  # length k-2
            feat = {}
            # raw angles
            for j,val in enumerate(sub_the):
                feat[f"theta_{j-m:+d}"] = float(val)
            # dihedrals
            for j,val in enumerate(sub_dih):
                feat[f"dih_{j-m:+d}"] = float(val)
            # deltas
            for j,val in enumerate(d1):
                feat[f"dtheta_{j-m:+d}->{j-m+1:+d}"] = float(val)
            for j,val in enumerate(d2):
                feat[f"ddtheta_{j-m:+d}->{j-m+2:+d}"] = float(val)
            # stats
            feat["theta_mean"] = float(np.mean(sub_the))
            feat["theta_std"] = float(np.std(sub_the))
            feat["dtheta_mean_abs"] = float(np.mean(np.abs(d1))) if len(d1) else 0.0
            feat["rms_window_mean_center2"] = float(rmsm[idx_by_res[r]])
            rows.append({
                "chain": ch, "center_residue": int(r), **feat
            })
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(description="Build per-residue theta table and k-window feature matrix")
    ap.add_argument("--angles_csv", required=True, help="*_adjacent_angles.csv from boxes")
    ap.add_argument("--normals_csv", required=True, help="*_normals.csv from boxes")
    ap.add_argument("--k", type=int, default=5, help="odd window size (default 5)")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)

    theta_df = build_theta_per_res(Path(args.angles_csv))
    theta_df = attach_quality_from_normals(theta_df, Path(args.normals_csv))
    theta_out = outdir / "theta_per_res.csv"
    theta_df.to_csv(theta_out, index=False)
    print(f"[ok] Wrote {theta_out} ({len(theta_df)} residues)")

    windows_df = make_windows(theta_df, k=args.k)
    win_out = outdir / f"theta_windows_k{args.k}.csv"
    windows_df.to_csv(win_out, index=False)
    print(f"[ok] Wrote {win_out} ({len(windows_df)} windows)")

if __name__ == "__main__":
    main()
