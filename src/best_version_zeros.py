import json, os
import pandas as pd
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
d = pd.read_csv(os.path.join(H, "raw_main.csv"))
d["y"] = d.choice == d.focal_pos
top = d[(d.high_rating == 1) & (d.high_count == 1) & (d.opt_title == 1)]
out = {"shelves": int(d.shelf_id.nunique()),
       "best_version_never_chosen": int((top.groupby("shelf_id").y.sum() == 0).sum()),
       "any_version_never_chosen": int((d.groupby("shelf_id").y.sum() == 0).sum())}
json.dump(out, open(os.path.join(H, "best_version_zeros.json"), "w"), indent=1)
print(out)
