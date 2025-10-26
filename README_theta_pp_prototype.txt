
ThetaPP Prototype: End-to-End Quickstart
========================================

What you’ll install (once):
- Python 3.10+
- pip packages: numpy, pandas, scikit-learn, matplotlib

Exact commands (macOS/Linux; Windows PowerShell similar):
---------------------------------------------------------
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -U pip
pip install numpy pandas scikit-learn matplotlib

Folder layout (make a working folder anywhere, e.g., theta_pp_proto/):
---------------------------------------------------------------------
theta_pp_proto/
  planes_from_backbone_ortho_boxes.py       # your existing script
  generate_normals_pml.py                   # optional overlay tool
  data/
    <your PDBs and boxes CSVs go here>
  out/
    (created by scripts)

Inputs you already have (example):
----------------------------------
- data/2dgn_boxes_adjacent_angles.csv
- data/2dgn_boxes_normals.csv

Step 1 — Build the per-residue theta table + sliding-window features
-------------------------------------------------------------------
python build_theta_dataset.py \
  --angles_csv data/2dgn_boxes_adjacent_angles.csv \
  --normals_csv data/2dgn_boxes_normals.csv \
  --k 5 \
  --out_dir out

Outputs:
- out/theta_per_res.csv        # residue r → theta_pp(r), dihedral(r), basic quality fields
- out/theta_windows_k5.csv     # one row per window centered on r, with features

Step 2 — Cluster windows to create a theta “alphabet”
-----------------------------------------------------
python cluster_theta_windows.py \
  --windows_csv out/theta_windows_k5.csv \
  --k 30 \
  --out_dir out

Outputs:
- out/windows_with_labels_k30.csv  # cluster_id per window (your fine-grained classes)
- out/cluster_summary_k30.csv      # per-cluster means/stds

Step 3 — Visualize the theta trace with cluster colors (quick sanity check)
---------------------------------------------------------------------------
python plot_theta_trace.py \
  --theta_csv out/theta_per_res.csv \
  --labels_csv out/windows_with_labels_k30.csv \
  --out_dir out

Outputs:
- out/theta_trace_k30.png

Notes & Tips
------------
- Start with k=5 for window size and k=30 clusters. Adjust after inspection.
- You can run planes_from_backbone_ortho_boxes.py on more PDBs, repeat Step 1–2
  to grow your dataset, then re-run clustering for a better alphabet.
- Later, you can train a supervised classifier (RF/XGBoost) on windows → cluster_id.
