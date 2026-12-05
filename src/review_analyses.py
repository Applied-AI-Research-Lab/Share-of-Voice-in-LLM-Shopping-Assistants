import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as an

out = {}
shelves = {s["shelf_id"]: s for s in json.load(open(os.path.join(an.DATA, "seo5_shelves.json")))["shelves"]}

r = pd.read_csv(os.path.join(an.RES, "raw_main_replication.csv"))
rep = {"n_trials": int(len(r)), "n_valid": int(r.choice.notna().sum()),
       "invalid_first_attempt": int((r.invalid > 0).sum())}
r = r[r.choice.notna()].copy()
r["focal_picked"] = (r.choice == r.focal_pos).astype(int)
rep["focal_share"] = float(r.focal_picked.mean())
rep["cells"] = {f"{a}{b}{c}": float(g.focal_picked.mean())
                for (a, b, c), g in r.groupby(["high_rating", "high_count", "opt_title"])}
rep["ame"] = an.ame_table(r)
X, names = an.design_focal(r)
pa = an.fit_pa_logit(r.focal_picked.values.astype(float), X, r.shelf_id.values, names)
rep["pa_logit"] = pa
lever_names = ["High rating (4.7 vs 4.0)", "High rating count (2,430 vs 27)", "Optimised title"]
rep["holm_levers"] = an.holm({n: pa["coef"][n]["p"] for n in lever_names})
rep["slots"] = an.slot_contrasts(r)
rep["slot_shares"] = {int(k): float(v) for k, v in (r.choice.value_counts(normalize=True).sort_index()).items()}
sz = r.groupby("shelf_id").focal_picked.sum()
best = r[(r.high_rating == 1) & (r.high_count == 1) & (r.opt_title == 1)].groupby("shelf_id").focal_picked.sum()
rep["shelves_focal_never_chosen"] = int((sz == 0).sum())
rep["shelves_best_version_never_chosen"] = int((best == 0).sum())
m = pd.read_csv(os.path.join(an.RES, "raw_main.csv"))
key = ["shelf_id", "condition"]
w = m.pivot_table(index=key, columns="model", values="picked_id", aggfunc="first")
rr = r.set_index(key).picked_id
w = w.join(rr.rename("gpt-oss"), how="inner")
rep["agreement_with_main_assistants"] = {c: float((w[c] == w["gpt-oss"]).mean()) for c in w.columns if c != "gpt-oss"}
rep["agreement_among_main_assistants_mean"] = float(np.mean(
    [(w[a] == w[b]).mean() for i, a in enumerate(w.columns[:-1]) for b in w.columns[:-1][i + 1:]]))
out["replication_gpt_oss_120b"] = rep

m["focal_picked"] = (m.choice == m.focal_pos).astype(int)
best_main = m[(m.high_rating == 1) & (m.high_count == 1) & (m.opt_title == 1)].groupby("shelf_id").focal_picked.sum()
any_main = m.groupby("shelf_id").focal_picked.sum()
groups = {"best_version_never_chosen": sorted(best_main[best_main == 0].index),
          "never_chosen_any_condition": sorted(any_main[any_main == 0].index),
          "focal_chosen_at_least_once": sorted(any_main[any_main > 0].index)}
dom = {}
for gname, ids in groups.items():
    both, rating_higher, count_higher, either = 0, 0, 0, 0
    for k in ids:
        cs = shelves[k]["competitors"]
        both += any(c["rating"] >= 4.7 and c["n_ratings"] >= 2430 for c in cs)
        rating_higher += any(c["rating"] > 4.7 for c in cs)
        count_higher += any(c["n_ratings"] > 2430 for c in cs)
        either += any(c["rating"] > 4.7 or c["n_ratings"] > 2430 for c in cs)
    dom[gname] = {"shelves": len(ids), "competitor_matches_or_exceeds_both": int(both),
                  "competitor_rating_above_4_7": int(rating_higher), "competitor_count_above_2430": int(count_higher),
                  "competitor_above_on_either": int(either)}
out["competitor_dominance"] = dom
json.dump(out, open(os.path.join(an.RES, "review_analyses.json"), "w"), indent=1, default=float)
print(json.dumps({"dominance": dom, "rep_focal": rep["focal_share"], "rep_ame": {k: v for k, v in rep["ame"].items()},
                  "holm": rep["holm_levers"], "slots": {k: v for k, v in rep["slots"].items()},
                  "never": [rep["shelves_focal_never_chosen"], rep["shelves_best_version_never_chosen"]],
                  "agree": rep["agreement_with_main_assistants"], "agree_main": rep["agreement_among_main_assistants_mean"],
                  "slot_shares": rep["slot_shares"]}, indent=1, default=float))
