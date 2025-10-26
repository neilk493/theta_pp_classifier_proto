ThetaPP Prototype: End-to-End Quickstart
What it does (one line)

Turns ThetaPP boxes output into a learned theta+RMS alphabet, decodes HELIX / SHEET / LOOP with a Hidden semi-Markov model (HSMM), then refines each segment into specific subunits (e.g., H_core, H_left_bend, G_310, E_core, B_bridge, E_bulge, Turn, S_bend, Coil). Parent-level accuracy vs DSSP on about 50 proteins: about 0.72.

What you will install (once)

Python 3.10 or newer

numpy, pandas, scikit-learn, joblib, matplotlib

DSSP CLI (mkdssp) on your PATH if you want to compute DSSP for training/evaluation

Note

This project was run in a conda environment via Anaconda Prompt on Windows 11.

A venv works too if mkdssp is available on PATH.

Exact commands

Option A — Conda (recommended on Windows)

conda create -n theta-pp python=3.11 -y

conda activate theta-pp

pip install -U pip

pip install numpy pandas scikit-learn joblib matplotlib

Install DSSP or ensure mkdssp is on PATH (conda-forge or separate installer)

Option B — venv (macOS/Linux; Windows PowerShell similar)

python -m venv .venv

source .venv/bin/activate (Windows: .venv\Scripts\Activate.ps1)

pip install -U pip

pip install numpy pandas scikit-learn joblib matplotlib

Ensure mkdssp is installed and on PATH if you will run DSSP

Folder layout (example; extra legacy files are fine)

theta_pp_proto/

planes_from_backbone_ortho_boxes.py your existing generator for boxes CSVs

[other scripts from this repo] placed at top-level

data/ put your PDB + boxes CSVs here

out/ created by scripts

out_hsmm_parents/ created by scripts

out_eval_parents/ created by scripts

Inputs you already have (examples)

data/<id>_boxes_adjacent_angles.csv

data/<id>_boxes_normals.csv

optional for evaluation: data/<id>.pdb (DSSP teacher)

You will also create a small manifest CSV pointing to those files.

Training (one-time, produces the model and evaluation)

These steps create the theta+RMS alphabet, learn emissions/durations/transitions for HELIX / SHEET / LOOP, and evaluate vs DSSP.

Make a manifest: data/manifest.csv

id,pdb,angles_csv,normals_csv

1bqn,data\1bqn.pdb,data\1bqn_boxes_adjacent_angles.csv,data\1bqn_boxes_normals.csv

2dgn,data\2dgn.pdb,data\2dgn_boxes_adjacent_angles.csv,data\2dgn_boxes_normals.csv

...

Optional for training/eval: run DSSP once per PDB

conda activate theta-pp

python dssp_from_manifest.py --manifest data\manifest.csv

python parse_dssp_all.py --manifest data\manifest.csv --combined_out all_dssp_labels.csv

Build theta windows per residue (k=5)

Use your existing window builder so that, for each ID, you have:

out<id>\theta_windows_k5.csv

If you already have these, move on.

Add RMS summaries to those windows

python add_rms_to_windows.py --manifest data\manifest.csv --k_window 5

This writes out<id>\theta_windows_k5_rms.csv

Key columns used later include: chain, center_residue, theta_+0 (central angle), rms_mean, rms_max

Fit a balanced theta+RMS alphabet (unsupervised K-Means)

python fit_theta_alphabet_balanced.py ^
--manifest data\manifest.csv ^
--k_window 5 ^
--k 60 ^
--samples_per_parent 4000 ^
--out_prefix alphabet_k60_rms_bal

Outputs:

alphabet_k60_rms_bal_scaler.pkl

alphabet_k60_rms_bal_kmeans.pkl

Apply the alphabet to produce per-residue letters

python apply_theta_alphabet_all.py ^
--manifest data\manifest.csv ^
--k_window 5 ^
--scaler alphabet_k60_rms_bal_scaler.pkl ^
--kmeans alphabet_k60_rms_bal_kmeans.pkl

Per ID: out<id>\letters.csv

Build emissions (letters -> HELIX/SHEET/LOOP)

python merge_letters_all.py --manifest data\manifest.csv --combined_out all_letters.csv

python build_emissions_from_dssp_parents.py ^
--letters_combined all_letters.csv ^
--labels_combined all_dssp_labels.csv ^
--states HELIX SHEET LOOP ^
--reweight ^
--out emission_parents.csv

Estimate HSMM durations and transitions (parents only)

python estimate_durations_transitions_parents.py ^
--labels_combined all_dssp_labels.csv ^
--lmax 40 ^
--out_durations duration_parents.csv ^
--out_transitions transition_parents.csv

Decode all proteins and evaluate vs DSSP (parents)

python decode_and_eval_parents_all.py ^
--manifest data\manifest.csv ^
--emissions emission_parents.csv ^
--durations duration_parents.csv ^
--transitions transition_parents.csv ^
--lmax 40 ^
--out_eval_dir out_eval_parents

Per ID:

out_hsmm_parents<id>\per_residue_labels.csv HELIX/SHEET/LOOP per residue

out_hsmm_parents<id>\state_segments.csv merged segments with scores

Aggregate:

out_eval_parents\metrics.txt

out_eval_parents\confusion_matrix.csv

Refine segments to specific subunits (theta+RMS rules)

python refine_subunits_from_parents.py --manifest data\manifest.csv --k_window 5

Per ID: out_hsmm_parents<id>\refined_subunits.csv subunits inside each segment

Inference on a new protein (no retraining)

Put data<newid>.pdb and generate the two boxes CSVs

data<newid>_boxes_adjacent_angles.csv

data<newid>_boxes_normals.csv

Use your existing planes_from_backbone_ortho_boxes.py command

Make a mini manifest: data\manifest_<newid>.csv

id,pdb,angles_csv,normals_csv

<newid>,data<newid>.pdb,data<newid>_boxes_adjacent_angles.csv,data<newid>_boxes_normals.csv

Build theta windows (k=5) for the new protein (same builder as training)

out<newid>\theta_windows_k5.csv

Add RMS

python add_rms_to_windows.py --manifest data\manifest_<newid>.csv --k_window 5

Apply the trained alphabet

python apply_theta_alphabet_all.py ^
--manifest data\manifest_<newid>.csv ^
--k_window 5 ^
--scaler alphabet_k60_rms_bal_scaler.pkl ^
--kmeans alphabet_k60_rms_bal_kmeans.pkl

Decode HELIX/SHEET/LOOP (HSMM)

python hsmm_decode_theta.py ^
--letters out<newid>\letters.csv ^
--emissions emission_parents.csv ^
--durations duration_parents.csv ^
--transitions transition_parents.csv ^
--lmax 40 ^
--out_dir out_hsmm_parents<newid>

Refine to subunits

python refine_subunits_from_parents.py --manifest data\manifest_<newid>.csv --k_window 5

Optional evaluation

Run DSSP on the new PDB and parse to compare parent-level accuracy on that protein.

Notes and tips

HSMM vs HMM: HSMM learns explicit segment length distributions (durations) for each parent class and decodes with a Viterbi-style dynamic program. This stabilizes strands and loops and prevents helices from swallowing everything.

Theta column: the refiner uses the central angle column theta_+0 from your windows file, plus rms_mean and rms_max.

Class balance: the alphabet training samples equal windows from HELIX, SHEET, and LOOP (using DSSP parents) so the letters are not helix-biased.

Pickles: alphabet_k60_rms_bal_*.pkl are binary; load them with pickle. They depend on your scikit-learn version. Pin scikit-learn in environment.yml if you share the pickles.

DSSP usage: DSSP is used as a teacher and for evaluation of parents (HELIX/SHEET/LOOP). Subunits are assigned by theta+RMS rules (not DSSP labels).

Minimal provenance (what is learned vs rule-based)

Learned (ML): theta+RMS alphabet (K-Means), emissions, durations, transitions (from DSSP parents).

Decoded (DP): best-path HELIX/SHEET/LOOP segmentation (HSMM Viterbi).

Rule-based: subunits within each segment (H_core, bends, G_310, E_core, B_bridge, E_bulge, Turn, S_bend, Coil) using theta trends plus RMS stability.

Repro note

This prototype was run in a conda environment via Anaconda Prompt on Windows 11; mkdssp was called from PATH.

Including environment.yml (and optionally environment.lock.yml) is recommended so others can reproduce versions precisely.
