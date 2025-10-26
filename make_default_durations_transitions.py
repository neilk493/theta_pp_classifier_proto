
#!/usr/bin/env python3
import argparse, pandas as pd
def main():
    ap = argparse.ArgumentParser(description="Write default duration priors and transition scores")
    ap.add_argument("--out_durations", required=True)
    ap.add_argument("--out_transitions", required=True)
    ap.add_argument("--lmax", type=int, default=40)
    args = ap.parse_args()
    states = list("HGIPEBTSC")
    means = {"H":11,"G":4,"I":6,"P":5,"E":8,"B":1,"T":4,"S":3,"C":6}
    rows = []
    for s in states:
        scale = max(2, int(means[s]/2))
        for l in range(1, args.lmax+1):
            score = -abs(l - means[s]) / float(scale)
            rows.append({"state": s, "len": l, "log_score": score})
    pd.DataFrame(rows).to_csv(args.out_durations, index=False)
    # transitions
    Trows = []
    for a in states:
        for b in states:
            sc = -0.5
            if a == b: sc = 0.5
            if a in "HGI" and b in "HGI": sc = 0.2 if a!=b else 0.5
            if a in "EB" and b in "EB": sc = 0.2 if a!=b else 0.5
            if b in "TS": sc = 0.0
            if b == "C": sc = 0.0
            Trows.append({"state_prev":a,"state_next":b,"log_score":sc})
    pd.DataFrame(Trows).to_csv(args.out_transitions, index=False)
    print(f"[ok] Wrote {args.out_durations}")
    print(f"[ok] Wrote {args.out_transitions}")
if __name__ == "__main__":
    main()
