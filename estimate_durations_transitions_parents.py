# estimate_durations_transitions_parents.py
import argparse, pandas as pd, numpy as np
from pathlib import Path
from collections import Counter, defaultdict

PARENT_MAP = {
    "H":"HELIX","G":"HELIX","I":"HELIX","P":"HELIX",
    "E":"SHEET","B":"SHEET",
    "T":"LOOP","S":"LOOP","C":"LOOP"
}

def contiguous_segments(df):
    segs = []
    for (pid, ch), g in df.groupby(["id","chain"]):
        g = g.sort_values("residue")
        prev = None; start=None; last=None
        for r,s in zip(g["residue"], g["parent"]):
            if prev is None:
                prev=s; start=r; last=r
            elif s==prev and r==last+1:
                last=r
            else:
                segs.append((pid,ch,prev,start,last,last-start+1))
                prev=s; start=r; last=r
        if prev is not None:
            segs.append((pid,ch,prev,start,last,last-start+1))
    return pd.DataFrame(segs, columns=["id","chain","state","start","end","length"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_combined", required=True)   # all_dssp_labels.csv
    ap.add_argument("--lmax", type=int, default=40)
    ap.add_argument("--out_durations", default="duration_parents.csv")
    ap.add_argument("--out_transitions", default="transition_parents.csv")
    ap.add_argument("--smoothing", type=float, default=1.0)
    args = ap.parse_args()

    lab = pd.read_csv(args.labels_combined)
    lab["parent"] = lab["state"].map(PARENT_MAP).fillna("LOOP")
    states = ["HELIX","SHEET","LOOP"]

    segs = contiguous_segments(lab)

    # Durations
    rows = []
    for s in states:
        g = segs[segs["state"]==s]
        lengths = g["length"].values if len(g) else np.array([],dtype=int)
        cnt = Counter(np.clip(lengths,1,args.lmax))
        total = sum(cnt.values()) + args.smoothing*args.lmax
        for L in range(1,args.lmax+1):
            num = cnt[L] + args.smoothing
            rows.append({"state":s,"len":L,"log_score":float(np.log(num/total))})
    pd.DataFrame(rows).to_csv(args.out_durations, index=False)

    # Transitions
    trans_cnt = defaultdict(float); total_prev = defaultdict(float)
    for (pid,ch), g in lab.groupby(["id","chain"]):
        g=g.sort_values("residue"); ss=g["parent"].tolist()
        for a,b in zip(ss[:-1], ss[1:]):
            trans_cnt[(a,b)]+=1.0; total_prev[a]+=1.0

    tr=[]
    for a in states:
        denom = total_prev[a] + args.smoothing*len(states)
        for b in states:
            num = trans_cnt[(a,b)] + args.smoothing
            tr.append({"state_prev":a,"state_next":b,"log_score":float(np.log(num/(denom if denom>0 else 1)))})
    pd.DataFrame(tr).to_csv(args.out_transitions, index=False)
    print(f"[ok] wrote {args.out_durations} and {args.out_transitions}")

if __name__ == "__main__":
    main()
