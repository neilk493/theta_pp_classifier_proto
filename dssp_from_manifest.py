# dssp_from_manifest.py
import argparse, csv, subprocess
from pathlib import Path

def run(cmd):
    print(">>>", " ".join(cmd))
    subprocess.check_call(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    with open(args.manifest) as fh:
        for row in csv.DictReader(fh):
            pid = row["id"]; pdb = row["pdb"]
            out_dssp = Path("data")/f"{pid}.dssp"
            run(["mkdssp", "-i", pdb, "-o", str(out_dssp)])

if __name__ == "__main__":
    main()
