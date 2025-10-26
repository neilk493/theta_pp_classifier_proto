# decode_and_eval_parents_all.py
import argparse, csv, subprocess
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

def run(cmd):
    print(">>>", " ".join(cmd))
    subprocess.check_call(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--emissions", required=True)
    ap.add_argument("--durations", required=True)
    ap.add_argument("--transitions", required=True)
    ap.add_argument("--lmax", type=int, default=40)
    ap.add_argument("--out_eval_dir", default="out_eval_parents")
    args = ap.parse_args()

    Path(args.out_eval_dir).mkdir(parents=True, exist_ok=True)

    allP=[]; allT=[]
    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]
            letters = Path("out")/pid/"letters.csv"
            outdir  = Path("out_hsmm_parents")/pid
            outdir.mkdir(parents=True, exist_ok=True)
            run(["python","hsmm_decode_theta.py",
                 "--letters",str(letters),
                 "--emissions",args.emissions,
                 "--durations",args.durations,
                 "--transitions",args.transitions,
                 "--lmax",str(args.lmax),
                 "--out_dir",str(outdir)])
            # collect for eval
            P = pd.read_csv(outdir/"per_residue_labels.csv"); P["id"]=pid
            T = pd.read_csv(Path("out")/pid/"dssp_labels.csv"); T["id"]=pid
            # collapse truth to parents
            parent_map = {"H":"HELIX","G":"HELIX","I":"HELIX","P":"HELIX",
                          "E":"SHEET","B":"SHEET",
                          "T":"LOOP","S":"LOOP","C":"LOOP"}
            T["state"]=T["state"].map(parent_map).fillna("LOOP")
            allP.append(P); allT.append(T)

    P = pd.concat(allP, ignore_index=True)
    T = pd.concat(allT, ignore_index=True)
    df = T.merge(P, on=["id","chain","residue"], how="inner", suffixes=("_true","_pred"))
    labels = ["HELIX","SHEET","LOOP"]
    rep = classification_report(df["state_true"], df["state_pred"], labels=labels, zero_division=0)
    cm  = confusion_matrix(df["state_true"], df["state_pred"], labels=labels)
    (Path(args.out_eval_dir)/"metrics.txt").write_text(rep)

    import numpy as np
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    cm_df.to_csv(Path(args.out_eval_dir)/"confusion_matrix.csv", index=False)
    print(f"[ok] wrote {args.out_eval_dir}\\metrics.txt and confusion_matrix.csv")

if __name__=="__main__":
    main()
