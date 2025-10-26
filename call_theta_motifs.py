
#!/usr/bin/env python3
import argparse, pandas as pd, numpy as np
from pathlib import Path

def contiguous_segments(df, key_cols, label_col):
    rows = []
    for key, grp in df.groupby(key_cols):
        grp = grp.sort_values("residue")
        cur_lab = None; start = None; end = None
        for r, lab in zip(grp["residue"].values, grp[label_col].values):
            if pd.isna(lab):
                if cur_lab is not None:
                    rows.append((*key, int(start), int(end), int(cur_lab)))
                    cur_lab = None; start = end = None
                continue
            lab = int(lab)
            if cur_lab is None:
                cur_lab = lab; start = end = r
            elif lab == cur_lab and r == end + 1:
                end = r
            else:
                rows.append((*key, int(start), int(end), int(cur_lab)))
                cur_lab = lab; start = end = r
        if cur_lab is not None:
            rows.append((*key, int(start), int(end), int(cur_lab)))
    seg_df = pd.DataFrame(rows, columns=key_cols + ["start_res","end_res","cluster_id"])
    seg_df["length"] = seg_df["end_res"] - seg_df["start_res"] + 1
    return seg_df

def classify_motif(theta_slice_deg):
    arr = np.asarray(theta_slice_deg, dtype=float)
    if len(arr) == 0 or np.all(np.isnan(arr)): return "unknown"
    v = arr[~np.isnan(arr)]
    if len(v) == 0: return "unknown"
    mean = np.mean(v); std = np.std(v)
    unsigned_mean = np.mean(np.abs(v))
    d1 = np.diff(v) if len(v) >= 2 else np.array([])
    if 120 <= np.abs(mean) <= 175 and std < 20:
        handed = "right" if mean > 0 else "left"
        if len(d1) >= 2:
            slope = np.mean(d1)
            if slope < -5: return f"helix_{handed}_left-bend"
            if slope > +5: return f"helix_{handed}_right-bend"
        return f"helix_{handed}_core"
    if unsigned_mean >= 160 and std < 15:
        return "beta_core"
    if len(v) <= 5 and 30 <= unsigned_mean <= 120:
        turn_dir = "left" if mean < 0 else "right"
        return f"turn_{turn_dir}"
    if 100 <= np.abs(mean) < 120 and std < 20:
        handed = "right" if mean > 0 else "left"
        return f"310_{handed}_segment"
    if 60 <= mean <= 100 and std < 25:
        return "polyprolineII_like"
    return "irregular"

def main():
    ap = argparse.ArgumentParser(description="Call theta-based micro-motifs from per-residue theta and cluster labels")
    ap.add_argument("--theta_csv", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_seg_len", type=int, default=3)
    args = ap.parse_args()

    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    th = pd.read_csv(args.theta_csv).rename(columns={"residue":"residue"})
    lb = pd.read_csv(args.labels_csv).rename(columns={"center_residue":"residue"})
    df = th.merge(lb[["chain","residue","cluster_id"]], on=["chain","residue"], how="left")
    df = df.sort_values(["chain","residue"])

    segs = contiguous_segments(df, ["chain"], "cluster_id")
    segs = segs[segs["length"] >= args.min_seg_len].reset_index(drop=True)

    rows = []
    for _, row in segs.iterrows():
        ch = row["chain"]; s = int(row["start_res"]); e = int(row["end_res"])
        sl = df[(df["chain"]==ch) & (df["residue"]>=s) & (df["residue"]<=e)]
        theta_vals = sl["theta_pp_deg"].values
        name = classify_motif(theta_vals)
        rows.append({
            "chain": ch,
            "start_res": s,
            "end_res": e,
            "length": int(row["length"]),
            "cluster_id": int(row["cluster_id"]),
            "theta_mean": float(np.nanmean(theta_vals)),
            "theta_std": float(np.nanstd(theta_vals)),
            "motif": name,
        })
    out_seg = outdir / "theta_segments.csv"
    pd.DataFrame(rows).to_csv(out_seg, index=False)

    per_res = df.copy()
    per_res["motif"] = "none"
    for r in rows:
        mask = (per_res["chain"]==r["chain"]) & (per_res["residue"]>=r["start_res"]) & (per_res["residue"]<=r["end_res"])
        per_res.loc[mask, "motif"] = r["motif"]
    out_res = outdir / "theta_per_res_with_motif.csv"
    per_res.to_csv(out_res, index=False)

    print(f"[ok] Wrote {out_seg}")
    print(f"[ok] Wrote {out_res}")

if __name__ == "__main__":
    main()
