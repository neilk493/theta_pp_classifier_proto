
#!/usr/bin/env python3
import argparse, pandas as pd, numpy as np
from pathlib import Path
def load_emissions(path):
    E = pd.read_csv(path)
    states = sorted(E["state"].unique())
    letters = sorted(E["letter_id"].unique())
    em = {s: {int(l): float(sc) for l, sc in grp[["letter_id","log_score"]].itertuples(index=False)}
          for s, grp in E.groupby("state")}
    default = {s: min(em[s].values()) if em[s] else -20.0 for s in states}
    return states, letters, em, default
def load_durations(path, lmax):
    D = pd.read_csv(path); dur = {}
    for s, grp in D.groupby("state"):
        v = np.full(lmax+1, -10.0, dtype=float)
        for l,sc in grp[["len","log_score"]].itertuples(index=False):
            l = int(l);  sc = float(sc)
            if 1<=l<=lmax: v[l]=sc
        dur[s]=v
    return dur
def load_transitions(path, states):
    T = pd.read_csv(path); Sidx={s:i for i,s in enumerate(states)}
    M = np.full((len(states),len(states)),-2.0,dtype=float)
    for _,r in T.iterrows():
        a,b,sc=r["state_prev"],r["state_next"],float(r["log_score"])
        if a in Sidx and b in Sidx: M[Sidx[a],Sidx[b]]=sc
    return M,Sidx
def viterbi_hsmm(letters, states, em, em_default, dur, trans, lmax):
    n=len(letters); S=len(states); NEG=-1e15
    dp=np.full((n+1,S),NEG); bp_len=np.full((n+1,S),-1,int); bp_prev=np.full((n+1,S),-1,int)
    # precompute emission scores per state per position and prefix sums
    em_scores=np.zeros((S,n))
    for si,s in enumerate(states):
        m=em[s]; d=em_default[s]
        em_scores[si,:]=[m.get(int(x),d) for x in letters]
    pref=np.zeros((S,n+1))
    for si in range(S): pref[si,1:]=np.cumsum(em_scores[si,:])
    for i in range(1,n+1):
        for si,s in enumerate(states):
            best=NEG; Lbest=-1; Pbest=-1
            maxL=min(lmax,i)
            for L in range(1,maxL+1):
                j=i-L
                emit=pref[si,i]-pref[si,j]
                score_len=dur[s][L]
                if j==0:
                    cand=emit+score_len
                    if cand>best: best=cand; Lbest=L; Pbest=-1
                else:
                    # choose best previous state
                    prev_scores=dp[j,:]+trans[:,si]
                    sp=int(np.argmax(prev_scores))
                    cand=prev_scores[sp]+emit+score_len
                    if cand>best: best=cand; Lbest=L; Pbest=sp
            dp[i,si]=best; bp_len[i,si]=Lbest; bp_prev[i,si]=Pbest
    end_i=n; last_s=int(np.argmax(dp[n,:]))
    labels=[None]*n; segments=[]
    while end_i>0 and last_s>=0:
        L=bp_len[end_i,last_s]; start=end_i-L
        segments.append((start,end_i-1,states[last_s],float(dp[end_i,last_s])))
        for t in range(start,end_i): labels[t]=states[last_s]
        last_s=bp_prev[end_i,last_s]; end_i=start
    segments.reverse()
    return labels,segments
def main():
    ap=argparse.ArgumentParser(description="HSMM Viterbi decoder for theta letters → DSSP-like states")
    ap.add_argument("--letters", required=True)
    ap.add_argument("--emissions", required=True)
    ap.add_argument("--durations", required=True)
    ap.add_argument("--transitions", required=True)
    ap.add_argument("--lmax", type=int, default=40)
    ap.add_argument("--out_dir", required=True)
    args=ap.parse_args()
    outdir=Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    states,_,em,em_default=load_emissions(args.emissions)
    dur=load_durations(args.durations,args.lmax)
    trans,_=load_transitions(args.transitions,states)
    L=pd.read_csv(args.letters)
    per_rows=[]; seg_rows=[]
    for ch,grp in L.groupby("chain"):
        grp=grp.sort_values("residue")
        letters=grp["letter_id"].astype(int).tolist()
        residues=grp["residue"].astype(int).tolist()
        labels,segments=viterbi_hsmm(letters,states,em,em_default,dur,trans,args.lmax)
        for r,lab in zip(residues,labels):
            per_rows.append({"chain":ch,"residue":r,"state":lab})
        for s0,s1,st,score in segments:
            seg_rows.append({"chain":ch,"start_res":residues[s0],"end_res":residues[s1],
                             "length":residues[s1]-residues[s0]+1,"state":st,"score":score})
    pd.DataFrame(per_rows).to_csv(outdir/"per_residue_labels.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(outdir/"state_segments.csv", index=False)
    print(f"[ok] Wrote {outdir/'per_residue_labels.csv'}")
    print(f"[ok] Wrote {outdir/'state_segments.csv'}")
if __name__=="__main__":
    main()
