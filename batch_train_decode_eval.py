# batch_train_decode_eval.py (fixed: no duplicate 'residue'; robust per-chain alignment)
import argparse, csv, os, subprocess, pandas as pd, numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

def run(cmd):
    print(">>>", " ".join(cmd))
    subprocess.check_call(cmd, shell=False)

def best_offset(Lc, Tc, max_shift=20):
    """Return (offset, overlap_rows) maximizing overlap for a given chain."""
    best = (0, -1)
    for off in range(-max_shift, max_shift+1):
        tmp = Lc.copy()
        tmp["residue_adj"] = tmp["residue"] + off
        ov = tmp.merge(Tc, left_on=["chain","residue_adj"], right_on=["chain","residue"], how="inner")
        if len(ov) > best[1]:
            best = (off, len(ov))
    return best

def align_letters_to_dssp(letters_csv, labels_csv, out_letters_csv, out_debug_txt):
    L = pd.read_csv(letters_csv)
    T = pd.read_csv(labels_csv)

    # Clean + types
    for df in (L, T):
        if "chain" not in df.columns: df["chain"] = ""
        if "residue" not in df.columns:
            raise SystemExit(f"{letters_csv}: missing residue column")
        df["chain"] = df["chain"].astype(str).fillna("")
        df["residue"] = df["residue"].astype(int)

    # If letters have blank chain:
    Lchains = sorted(L["chain"].unique())
    Tchains = sorted(T["chain"].astype(str).unique())
    dbg_lines = []
    dbg_lines.append(f"chains_letters: {Lchains}\n")
    dbg_lines.append(f"chains_dssp   : {Tchains}\n")

    # If letters chain is empty string only:
    if set(Lchains) == {""}:
        # Try to map ALL letters to the single DSSP chain that gives best overlap (with offset)
        best_global = (None, 0, -1)  # (chain, offset, overlap)
        for ch in Tchains:
            Ltmp = L.copy(); Ltmp["chain"] = ch
            off, ov = best_offset(Ltmp, T[T["chain"]==ch])
            if ov > best_global[2]:
                best_global = (ch, off, ov)
        ch, off, ov = best_global
        dbg_lines.append(f"mapped blank letters chain -> '{ch}' with offset {off}, overlap {ov}\n")
        L["chain"] = ch
        L["residue_adj"] = L["residue"] + off
        # Drop original residue, rename adj → residue (avoid duplicate column names)
        L = L.drop(columns=["residue"]).rename(columns={"residue_adj":"residue"})
        # Done aligning (single-chain mapping)
        L = L[["chain","residue","letter_id"]].drop_duplicates(subset=["chain","residue"]).sort_values(["chain","residue"])
        L.to_csv(out_letters_csv, index=False)
        with open(out_debug_txt,"w") as fh:
            fh.writelines(dbg_lines)
            # report post-overlap:
            M = L.merge(T, on=["chain","residue"], how="inner")
            fh.write(f"post-adjust overlap rows: {len(M)} / letters rows: {len(L)}\n")
        return len(L)

    # Otherwise: per-chain alignment on intersecting chains
    keep = []
    for ch in Tchains:
        Lc = L[L["chain"]==ch]
        Tc = T[T["chain"]==ch]
        if Lc.empty or Tc.empty: 
            continue
        off, ov = best_offset(Lc, Tc)
        dbg_lines.append(f"chain {ch}: offset {off}, overlap {ov}\n")
        if ov <= 0:
            continue
        Lc = Lc.copy()
        Lc["residue_adj"] = Lc["residue"] + off
        keep.append(Lc)

    if not keep:
        # No overlapping chains found; write debug and return 0
        with open(out_debug_txt,"w") as fh:
            fh.writelines(dbg_lines)
            fh.write("No overlapping chains; nothing written.\n")
        return 0

    L2 = pd.concat(keep, ignore_index=True)

    # Replace original residue with adjusted and ensure unique column names
    if "residue_adj" not in L2.columns:
        raise SystemExit("Internal error: residue_adj missing.")
    L2 = L2.drop(columns=["residue"]).rename(columns={"residue_adj":"residue"})

    # Keep only necessary columns, drop duplicate (chain,residue) pairs if any
    Out = (L2[["chain","residue","letter_id"]]
           .drop_duplicates(subset=["chain","residue"])
           .sort_values(["chain","residue"]))

    # Write debug info
    with open(out_debug_txt,"w") as fh:
        fh.writelines(dbg_lines)
        M = Out.merge(T, on=["chain","residue"], how="inner")
        fh.write(f"post-adjust overlap rows: {len(M)} / letters rows: {len(Out)}\n")

    Out.to_csv(out_letters_csv, index=False)
    return len(Out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="CSV with id,pdb,angles_csv,normals_csv")
    ap.add_argument("--k", type=int, default=40, help="alphabet size")
    ap.add_argument("--lmax", type=int, default=40, help="HSMM max segment length")
    ap.add_argument("--smoothing", type=float, default=10.0, help="emission smoothing")
    args = ap.parse_args()

    base = Path(".")
    (base/"models").mkdir(exist_ok=True)
    (base/"out").mkdir(exist_ok=True)
    (base/"out_hsmm").mkdir(exist_ok=True)
    (base/"out_eval").mkdir(exist_ok=True)
    (base/"out_debug").mkdir(exist_ok=True)

    rows = list(csv.DictReader(open(args.manifest, newline="")))
    if not rows:
        raise SystemExit("Manifest is empty.")

    # 1) Build windows per protein
    window_paths = []
    for r in rows:
        pid = r["id"]
        outdir = base/"out"/pid
        outdir.mkdir(parents=True, exist_ok=True)
        run(["python","build_theta_dataset.py",
             "--angles_csv", r["angles_csv"],
             "--normals_csv", r["normals_csv"],
             "--k","5","--out_dir", str(outdir)])
        window_paths.append(str(outdir/"theta_windows_k5.csv"))

    # 2) Fit global alphabet
    run(["python","fit_theta_alphabet.py","--windows_csvs", *window_paths,
         "--k", str(args.k), "--out_prefix", f"models{os.sep}alphabet_k{args.k}"])
    scaler = f"models{os.sep}alphabet_k{args.k}_scaler.pkl"
    kmeans = f"models{os.sep}alphabet_k{args.k}_kmeans.pkl"

    # 3) Apply alphabet + DSSP + chain-safe alignment
    letters_paths, labels_paths = [], []
    for r in rows:
        pid = r["id"]
        outdir = base/"out"/pid
        win_csv = str(outdir/"theta_windows_k5.csv")
        raw_letters_csv = str(outdir/"letters_raw.csv")
        run(["python","apply_theta_alphabet.py",
             "--windows_csv", win_csv, "--scaler", scaler, "--kmeans", kmeans,
             "--out_letters", raw_letters_csv])

        dssp_path = str(outdir/f"{pid}.dssp")
        run(["mkdssp","-i", r["pdb"], "-o", dssp_path])
        labels_csv = str(outdir/"dssp_labels.csv")
        run(["python","parse_dssp_to_labels.py","--dssp", dssp_path,"--out", labels_csv])

        aligned_letters_csv = str(outdir/"letters.csv")
        dbg = str(base/"out_debug"/f"{pid}_align.txt")
        n_rows = align_letters_to_dssp(raw_letters_csv, labels_csv, aligned_letters_csv, dbg)
        if n_rows == 0:
            print(f"[warn] {pid}: zero aligned letters; skipping from training")
            continue

        letters_paths.append(aligned_letters_csv)
        labels_paths.append(labels_csv)

    # 4) Train emissions on aligned residues (strong smoothing)
    all_letters = pd.concat([pd.read_csv(p) for p in letters_paths], ignore_index=True)
    all_labels  = pd.concat([pd.read_csv(p) for p in labels_paths],  ignore_index=True)
    all_letters.to_csv("models\\all_letters.csv", index=False)
    all_labels.to_csv("models\\all_dssp_labels.csv", index=False)

    run(["python","build_emissions_from_dssp.py",
         "--letters","models\\all_letters.csv",
         "--labels","models\\all_dssp_labels.csv",
         "--states","H","G","I","P","E","B","T","S","C",
         "--smoothing", str(args.smoothing),
         "--out","models\\emission_scores.csv"])

    # 5) Durations & transitions (anti-B tiling)
    run(["python","make_default_durations_transitions.py",
         "--out_durations","models\\duration_priors.csv",
         "--out_transitions","models\\transition_scores.csv",
         "--lmax", str(args.lmax)])

    # 6) Decode + per-protein eval
    for r in rows:
        pid = r["id"]
        letters_csv = str(base/"out"/pid/"letters.csv")
        labels_csv  = str(base/"out"/pid/"dssp_labels.csv")
        if not (Path(letters_csv).exists() and Path(labels_csv).exists()):
            print(f"[warn] {pid}: missing aligned letters or DSSP; skipping")
            continue

        outdir_h = base/"out_hsmm"/pid
        outdir_h.mkdir(parents=True, exist_ok=True)

        run(["python","hsmm_decode_theta.py",
             "--letters", letters_csv,
             "--emissions","models\\emission_scores.csv",
             "--durations","models\\duration_priors.csv",
             "--transitions","models\\transition_scores.csv",
             "--lmax", str(args.lmax),
             "--out_dir", str(outdir_h)])

        out_eval = base/"out_eval"/pid
        out_eval.mkdir(parents=True, exist_ok=True)
        run(["python","evaluate_against_dssp.py",
             "--pred", str(outdir_h/"per_residue_labels.csv"),
             "--truth", labels_csv,
             "--out", str(out_eval)])

    # 7) Aggregate eval
    big_true, big_pred = [], []
    for r in rows:
        pid = r["id"]
        Tpath = base/"out"/pid/"dssp_labels.csv"
        Ppath = base/"out_hsmm"/pid/"per_residue_labels.csv"
        if not (Tpath.exists() and Ppath.exists()):
            continue
        T = pd.read_csv(Tpath)
        P = pd.read_csv(Ppath)
        M = T.merge(P, on=["chain","residue"], how="inner", suffixes=("_true","_pred"))
        big_true.extend(M["state_true"].tolist())
        big_pred.extend(M["state_pred"].tolist())

    out_all = base/"out_eval"/"ALL"
    out_all.mkdir(parents=True, exist_ok=True)
    if big_true:
        labels = sorted(set(big_true) | set(big_pred))
        rep = classification_report(big_true, big_pred, labels=labels, zero_division=0)
        cm = confusion_matrix(big_true, big_pred, labels=labels)
        with open(out_all/"metrics.txt","w") as fh:
            fh.write("Aggregate metrics across proteins with successful decode\n\n")
            fh.write(rep)
        pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels]).to_csv(out_all/"confusion_matrix.csv", index=False)
        print("[ok] Wrote out_eval\\ALL\\metrics.txt")
    else:
        with open(out_all/"metrics.txt","w") as fh:
            fh.write("No aggregate eval (no overlapping residues after alignment). See out_debug/ for details.\n")
        print("[warn] No aggregate eval; check out_debug/*_align.txt")

if __name__ == "__main__":
    main()
