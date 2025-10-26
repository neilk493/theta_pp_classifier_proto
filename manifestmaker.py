
import os, csv, re
root = r"C:\Users\neilk\Downloads\theta_pp_proto"
data = os.path.join(root,"data")
rows = [("id","pdb","angles_csv","normals_csv")]
ids = set()
for f in os.listdir(data):
    m = re.match(r"(.+)_boxes_adjacent_angles\.csv$", f)
    if not m: continue
    pid = m.group(1)
    ang = f"{data}\\{pid}_boxes_adjacent_angles.csv"
    nor = f"{data}\\{pid}_boxes_normals.csv"
    pdb = f"{data}\\{pid}.pdb"
    if os.path.exists(nor) and os.path.exists(pdb):
        rows.append((pid, f"data\\{pid}.pdb", f"data\\{pid}_boxes_adjacent_angles.csv", f"data\\{pid}_boxes_normals.csv"))
with open(os.path.join(root,"manifest.csv"),"w",newline="") as fh:
    csv.writer(fh).writerows(rows)
print("[ok] wrote manifest.csv with", len(rows)-1, "proteins")
PY
