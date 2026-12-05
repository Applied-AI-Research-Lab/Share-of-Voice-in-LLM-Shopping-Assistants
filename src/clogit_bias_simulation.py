import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as an

FEATS = ["f_rating", "f_count", "f_title"] + [f"slot{k}" for k in range(2, 9)]
SEED = 20261205


def simulate(m, rng, sigma, focal_shift, beta, delta):
    keys = {}
    choice = np.empty(len(m), dtype=int)
    slot_eff = -delta * np.arange(8) / 7.0
    for i, r in enumerate(m.itertuples()):
        order = json.loads(r.order)
        u = np.empty(8)
        for s, aid in enumerate(order):
            focal = (s + 1) == r.focal_pos
            k = (r.model, r.shelf_id, "F" if focal else aid)
            if k not in keys:
                keys[k] = rng.normal(0, sigma) + (focal_shift if focal else 0.0)
            u[s] = keys[k] + slot_eff[s]
            if focal:
                u[s] += beta[0] * r.high_rating + beta[1] * r.high_count + beta[2] * r.opt_title
        p = np.exp(u - u.max()); p /= p.sum()
        choice[i] = rng.choice(8, p=p) + 1
    out = m.copy()
    out["choice"] = choice
    return out


def summary(sim):
    g = sim.assign(pick=[json.loads(o)[c - 1] if c != fp else "F"
                         for o, c, fp in zip(sim.order, sim.choice, sim.focal_pos)])
    ident = g.groupby(["model", "shelf_id"]).pick.nunique().ge(2).mean()
    return float(ident), float((sim.choice == sim.focal_pos).mean())


def fit(sim):
    L = an.long_with_ref(sim, restrict=True)
    f = an.fit_clogit_ref(L, FEATS, ridge=0.0)
    cmp = an.lever_comparison(f, FEATS)
    return {k: v["b"] for k, v in cmp["log_odds"].items()}, cmp["differences"]["title - slot1_vs_slot8"], int(L.group.nunique()), f["at_bound"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    m = pd.read_csv(os.path.join(an.RES, "raw_main.csv"))
    m = m[m.choice.notna()].copy()
    rng = np.random.default_rng(SEED)
    if a.calibrate:
        for sigma in (2.0, 3.0, 4.0, 5.0):
            for shift in (-3.0, -2.0, -1.0):
                s = simulate(m, rng, sigma, shift, (1.5, 1.5, 0.4), 0.4)
                print(sigma, shift, summary(s), flush=True)
        sys.exit()
    SIGMA, SHIFT = 5.0, -2.5
    scenarios = {"title_equals_position": {"beta": (1.5, 1.5, 0.5), "delta": 0.5, "shift": SHIFT},
                 "title_below_position": {"beta": (2.0, 2.0, 0.4), "delta": 0.8, "shift": SHIFT},
                 "near_estimated_values": {"beta": (5.0, 4.7, 1.3), "delta": 1.4, "shift": -7.5}}
    out = {"design": {"sigma_listing_intercept": SIGMA, "focal_intercept_shift": SHIFT, "reps": a.reps,
                      "seed": SEED, "estimator": "src/analyze.py long_with_ref(restrict=True) + fit_clogit_ref(ridge=0)"}}
    for name, sc in scenarios.items():
        b, d = sc["beta"], sc["delta"]
        truth = {"rating": b[0], "count": b[1], "title": b[2], "slot1_vs_slot8": d}
        est, diffs, rej, ident, focal, groups, bound = [], [], [], [], [], [], []
        for r in range(a.reps):
            sim = simulate(m, rng, SIGMA, sc["shift"], b, d)
            i, fs = summary(sim)
            e, df_, ng, ab = fit(sim)
            est.append(e); diffs.append(df_["diff"]); rej.append(df_["p"] < 0.05)
            ident.append(i); focal.append(fs); groups.append(ng); bound.append(ab)
            if (r + 1) % 25 == 0:
                print(name, r + 1, flush=True)
        E = pd.DataFrame(est)
        out[name] = {
            "truth": truth, "focal_intercept_shift": sc["shift"],
            "mean_estimate": E.mean().to_dict(),
            "inflation_ratio_of_mean": {k: float(E[k].mean() / truth[k]) for k in truth},
            "median_estimate": E.median().to_dict(),
            "title_minus_position": {"true": b[2] - d, "mean_estimate": float(np.mean(diffs)),
                                     "p2.5_p97.5": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                                     "share_rejected_at_5pct": float(np.mean(rej))},
            "simulated_identifiable_share": float(np.mean(ident)), "simulated_focal_share": float(np.mean(focal)),
            "mean_groups_kept": float(np.mean(groups)), "share_fits_at_bound": float(np.mean(bound)),
        }
    json.dump(out, open(os.path.join(an.RES, "clogit_bias_simulation.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
