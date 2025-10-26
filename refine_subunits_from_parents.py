# refine_subunits_from_parents.py
# Refines HELIX/SHEET/LOOP segments into specific subunits using your exact columns:
# - theta_windows_k5_rms.csv: chain, center_residue, theta_+0, rms_mean, rms_max
# - state_segments.csv: chain, start_res, end_res, state (HELIX/SHEET/LOOP)

import argparse, pandas as pd, numpy as np
from pathlib import Path

# === Your schema (hard-coded to avoid any ambiguity) ===
THETA_COL = "theta_+0"      # central theta column in windows file
RMS_MEAN_COL = "rms_mean"
RMS_MAX_COL  = "rms_max"

# === Tunable thresholds (start here; adjust after inspecting outputs) ===
THETA_HELIX_MIN   = 120.0    # |theta| mean above this → helix-like
DELTA_THETA_BEND  = 5.0      # deg per residue slope threshold → left/right bend
RMS_SPIKE         = 1.0      # high RMS spike flag for bulges/irregularity

def load_theta_series_exact(pid: str, k_window: int) -> pd.DataFrame:
    """
    Load per-residue theta from out/<pid>/theta_windows_k<k>_rms.csv
    using the exact central column 'theta_+0'.
    Returns columns: chain, residue, theta
    """
    p = Path("out")/pid/f"theta_windows_k{k_window}_rms.csv"
    if not p.exists():
        raise SystemExit(f"Missing file: {p}")
    W = pd.read_csv(p)

    # Validate required columns
    for col in ["chain", "center_residue", THETA_COL, RMS_MEAN_COL, RMS_MAX_COL]:
        if col not in W.columns:
            raise SystemExit(f"{p} must contain column '{col}'. Found: {list(W.columns)}")

    out = W[["chain", "center_residue", THETA_COL]].rename(
        columns={"center_residue": "residue", THETA_COL: "theta"}
    )
    return out

def load_rms_exact(pid: str, k_window: int) -> pd.DataFrame:
    p = Path("out")/pid/f"theta_windows_k{k_window}_rms.csv"
    W = pd.read_csv(p)
    return W[["chain", "center_residue", RMS_MEAN_COL, RMS_MAX_COL]].rename(
        columns={"center_residue": "residue"}
    )

def annotate_helix(seg_df: pd.DataFrame) -> str:
    L = len(seg_df)
    if L == 0:
        return "H_core"
    mean_abs = seg_df["theta"].abs().mean()
    slope = (seg_df["theta"].iloc[-1] - seg_df["theta"].iloc[0]) / max(L, 1)
    if L <= 4 and mean_abs >= THETA_HELIX_MIN:
        return "G_310"
    elif slope >= DELTA_THETA_BEND:
        return "H_right_bend"
    elif slope <= -DELTA_THETA_BEND:
        return "H_left_bend"
    else:
        return "H_core"

def annotate_sheet(seg_df: pd.DataFrame, rms_row: dict) -> str:
    L = len(seg_df)
    if L == 0:
        return "E_core"
    if L <= 2:
        return "B_bridge"
    dtheta = seg_df["theta"].diff().abs().fillna(0)
    if (dtheta > (2 * DELTA_THETA_BEND)).any() or (rms_row.get(RMS_MAX_COL, 0) > RMS_SPIKE):
        return "E_bulge"
    return "E_core"

def annotate_loop(seg_df: pd.DataFrame) -> str:
    L = len(seg_df)
    if L == 0:
        return "Coil"
    if 3 <= L <= 5:
        return "Turn"
    slope = (seg_df["theta"].iloc[-1] - seg_df["theta"].iloc[0]) / max(L, 1)
    if abs(slope) > DELTA_THETA_BEND:
        return "S_bend"
    return "Coil"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--k_window", type=int, default=5)
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)

    for row in manifest.to_dict(orient="records"):
        pid = str(row["id"])
        seg_path = Path("out_hsmm_parents")/pid/"state_segments.csv"
        per_path = Path("out_hsmm_parents")/pid/"per_residue_labels.csv"
        win_rms_path = Path("out")/pid/f"theta_windows_k{args.k_window}_rms.csv"

        # Ensure prerequisites exist
        for p in [seg_path, per_path, win_rms_path]:
            if not p.exists():
                print(f"[skip] {pid}: missing {p}")
                break
        else:
            # Load theta series and RMS summaries (using exact column names)
            theta = load_theta_series_exact(pid, args.k_window)           # chain, residue, theta
            rmsdf = load_rms_exact(pid, args.k_window)                    # chain, residue, rms_mean, rms_max
            segs  = pd.read_csv(seg_path)

            out_rows = []
            for _, s in segs.iterrows():
                ch = s["chain"]; parent = s["state"]; a=int(s["start_res"]); b=int(s["end_res"])
                seg_th = theta[(theta["chain"]==ch) & (theta["residue"].between(a,b))].copy()
                rms    = rmsdf[(rmsdf["chain"]==ch) & (rmsdf["residue"].between(a,b))]
                rms_row = {
                    RMS_MEAN_COL: float(rms[RMS_MEAN_COL].mean()) if len(rms) else np.nan,
                    RMS_MAX_COL:  float(rms[RMS_MAX_COL].max())  if len(rms) else np.nan
                }

                if parent == "HELIX":
                    subtype = annotate_helix(seg_th)
                elif parent == "SHEET":
                    subtype = annotate_sheet(seg_th, rms_row)
                else:
                    subtype = annotate_loop(seg_th)

                out_rows.append({
                    "id": pid,
                    "chain": ch,
                    "parent_state": parent,
                    "start_res": a,
                    "end_res": b,
                    "length": b - a + 1,
                    "theta_mean": float(seg_th["theta"].mean()) if len(seg_th) else np.nan,
                    RMS_MEAN_COL: rms_row[RMS_MEAN_COL],
                    RMS_MAX_COL:  rms_row[RMS_MAX_COL],
                    "subunit": subtype
                })

            outp = Path("out_hsmm_parents")/pid/"refined_subunits.csv"
            pd.DataFrame(out_rows).to_csv(outp, index=False)
            print(f"[ok] {pid}: wrote {outp}")

if __name__ == "__main__":
    main()
