import argparse, csv, os, subprocess
from pathlib import Path

def run(cmd): print(">>>"," ".join(cmd)); subprocess.check_call(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    with open(args.manifest) as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            pid = row["id"]
            angles = row["angles_csv"]
            normals = row["normals_csv"]
            out_dir = Path("out")/pid
            out_dir.mkdir(parents=True, exist_ok=True)
            run(["python","build_theta_dataset.py",
                 "--angles_csv", angles,
                 "--normals_csv", normals,
                 "--k", str(args.k),
                 "--out_dir", str(out_dir)])

if __name__=="__main__":
    main()
