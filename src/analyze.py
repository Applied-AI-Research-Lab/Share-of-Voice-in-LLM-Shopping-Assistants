import itertools
import json
import os
import re
import sqlite3

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
B = 2000
RNG = np.random.default_rng(20261129)
GH_X, GH_W = np.polynomial.hermite.hermgauss(40)


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def fit_ri_logit(y, X, groups, names):
    g_codes, g_idx = np.unique(groups, return_inverse=True)
    G = len(g_codes)
    p = X.shape[1]

    def nll(theta):
        beta, log_s = theta[:p], theta[p]
        s = np.exp(log_s)
        eta = X @ beta
        b = np.sqrt(2) * s * GH_X
        lin = eta[:, None] + b[None, :]
        ll_obs = y[:, None] * lin - np.logaddexp(0, lin)
        llg = np.zeros((G, len(GH_X)))
        np.add.at(llg, g_idx, ll_obs)
        m = llg.max(axis=1, keepdims=True)
        lg = m[:, 0] + np.log((np.exp(llg - m) * GH_W[None, :]).sum(1) / np.sqrt(np.pi))
        return -lg.sum()

    th0 = np.zeros(p + 1)
    ybar = min(max(y.mean(), 0.01), 0.99)
    th0[0] = np.log(ybar / (1 - ybar))
    th0[p] = 0.0
    bounds = [(-20, 20)] * p + [(-6, 3)]
    r = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-7})
    H = numerical_hessian(nll, r.x)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = {"n_obs": int(len(y)), "n_groups": int(G), "loglik": float(-r.fun),
           "converged": bool(r.success), "sigma_u": float(np.exp(r.x[p])),
           "sigma_u_ci": [float(np.exp(r.x[p] - 1.96 * se[p])), float(np.exp(r.x[p] + 1.96 * se[p]))],
           "coef": {}}
    for i, nm in enumerate(names):
        b, s = r.x[i], se[i]
        out["coef"][nm] = {"b": float(b), "se": float(s), "z": float(b / s) if s > 0 else None,
                           "p": float(2 * stats.norm.sf(abs(b / s))) if s > 0 else None,
                           "OR": float(np.exp(b)), "OR_ci": [float(np.exp(b - 1.96 * s)),
                                                              float(np.exp(b + 1.96 * s))]}
    out["_theta"] = r.x.tolist()
    return out


def numerical_hessian(f, x, eps=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e_i = np.zeros(n); e_i[i] = eps
            e_j = np.zeros(n); e_j[j] = eps
            v = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * eps * eps)
            H[i, j] = H[j, i] = v
    return H


def fit_pa_logit(y, X, clusters, names):
    def nll(b):
        eta = X @ b
        return -np.sum(y * eta - np.logaddexp(0, eta))

    def grad(b):
        pr = 1 / (1 + np.exp(-(X @ b)))
        return -X.T @ (y - pr)

    b = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method="L-BFGS-B",
                          bounds=[(-20, 20)] * X.shape[1], options={"maxiter": 5000}).x
    pr = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (pr * (1 - pr))[:, None]).T @ X
    S = pd.DataFrame(X * (y - pr)[:, None]).groupby(clusters).sum().values
    Hi = np.linalg.pinv(H)
    V = Hi @ S.T @ S @ Hi
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return {"n_obs": int(len(y)), "n_clusters": int(len(np.unique(clusters))),
            "coef": {nm: {"b": float(b[i]), "se": float(se[i]), "OR": float(np.exp(b[i])),
                          "OR_ci": [float(np.exp(b[i] - 1.96 * se[i])), float(np.exp(b[i] + 1.96 * se[i]))],
                          "p": float(2 * stats.norm.sf(abs(b[i] / se[i]))) if se[i] > 0 else None}
                     for i, nm in enumerate(names)}}


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def design_focal(d, interactions=False, pos=True, assistant_fe=False):
    cols, names = [np.ones(len(d))], ["Intercept"]
    for c, nm in (("high_rating", "High rating (4.7 vs 4.0)"),
                  ("high_count", "High rating count (2,430 vs 27)"),
                  ("opt_title", "Optimised title")):
        cols.append(d[c].values.astype(float)); names.append(nm)
    if interactions:
        for a, b_, nm in (("high_rating", "high_count", "Rating x Count"),
                          ("high_rating", "opt_title", "Rating x Title"),
                          ("high_count", "opt_title", "Count x Title")):
            cols.append((d[a] * d[b_]).values.astype(float)); names.append(nm)
        cols.append((d.high_rating * d.high_count * d.opt_title).values.astype(float))
        names.append("Rating x Count x Title")
    if pos:
        for k in range(2, 9):
            cols.append((d.focal_pos == k).values.astype(float)); names.append(f"Focal slot {k}")
    if assistant_fe:
        for m in sorted(d.model.unique())[1:]:
            cols.append((d.model == m).values.astype(float)); names.append(f"Assistant: {m}")
    return np.column_stack(cols), names


def fit_clogit(df_alt, feat_cols, item_col, group_col, cluster_col, ridge=0.1):
    items = sorted(df_alt[item_col].unique())
    fe_items = [i for i in items if not str(i).endswith("|F")]
    fe_index = {it: j for j, it in enumerate(fe_items)}
    Xf = df_alt[feat_cols].values.astype(float)
    nfe = len(fe_items)
    fe_col = df_alt[item_col].map(lambda v: fe_index.get(v, -1)).values
    g = pd.factorize(df_alt[group_col])[0]
    ch = df_alt["chosen"].values.astype(float)
    k = Xf.shape[1]
    G = g.max() + 1

    def parts(theta):
        beta, alpha = theta[:k], theta[k:]
        u = Xf @ beta + np.where(fe_col >= 0, alpha[np.clip(fe_col, 0, None)], 0.0)
        mx = np.zeros(G); np.maximum.at(mx, g, u) if False else None
        mx = pd.Series(u).groupby(g).transform("max").values
        e = np.exp(u - mx)
        den = np.bincount(g, weights=e, minlength=G)
        pr = e / den[g]
        return u, pr

    def f(theta):
        u, pr = parts(theta)
        ll = np.sum(ch * np.log(pr + 1e-300))
        return -ll + ridge * np.sum(theta[k:] ** 2)

    def grad(theta):
        u, pr = parts(theta)
        r = ch - pr
        gb = Xf.T @ r
        ga = np.bincount(fe_col[fe_col >= 0], weights=r[fe_col >= 0], minlength=nfe)
        return -np.concatenate([gb, ga]) + np.concatenate([np.zeros(k), 2 * ridge * theta[k:]])

    th = optimize.minimize(f, np.zeros(k + nfe), jac=grad, method="L-BFGS-B",
                           options={"maxiter": 5000, "gtol": 1e-7}).x
    Z = np.zeros((len(df_alt), k + nfe))
    Z[:, :k] = Xf
    rows = np.where(fe_col >= 0)[0]
    Z[rows, k + fe_col[rows]] = 1.0
    u, pr = parts(th)
    Zp = Z * pr[:, None]
    ZB = np.zeros((G, Z.shape[1]))
    np.add.at(ZB, g, Zp)
    H = Z.T @ Zp - ZB.T @ ZB
    H[k:, k:] += 2 * ridge * np.eye(nfe)
    sc = Z * (ch - pr)[:, None]
    cl = df_alt[cluster_col].values
    S = pd.DataFrame(sc).groupby(cl).sum().values
    Hinv = np.linalg.pinv(H)
    V = Hinv @ (S.T @ S) @ Hinv
    se = np.sqrt(np.clip(np.diag(V)[:k], 0, None))
    return {nm: {"b": float(th[i]), "se": float(se[i]), "OR": float(np.exp(th[i])),
                 "OR_ci": [float(np.exp(th[i] - 1.96 * se[i])), float(np.exp(th[i] + 1.96 * se[i]))],
                 "p": float(2 * stats.norm.sf(abs(th[i] / se[i]))) if se[i] > 0 else None}
            for i, nm in enumerate(feat_cols)}


def main_alt_long(m):
    rows = []
    for r in m.itertuples():
        order = json.loads(r.order)
        for slot, aid in enumerate(order, 1):
            focal = slot == r.focal_pos
            rows.append(dict(trial=f"{r.shelf_id}|{r.condition}|{r.model}", shelf=r.shelf_id,
                             model=r.model,
                             item=f"{r.model}|{r.shelf_id}|F" if focal else f"{r.model}|{r.shelf_id}|{aid}",
                             chosen=int(r.choice == slot),
                             f_rating=int(focal and r.high_rating), f_count=int(focal and r.high_count),
                             f_title=int(focal and r.opt_title),
                             **{f"slot{k}": int(slot == k) for k in range(2, 9)}))
    return pd.DataFrame(rows)


def ame_table(d):
    out = {}
    shelves = d.shelf_id.unique()
    by = {s: g for s, g in d.groupby("shelf_id")}

    def effects(dd):
        e = {}
        for f in ("high_rating", "high_count", "opt_title"):
            e[f] = dd[dd[f] == 1].focal_picked.mean() - dd[dd[f] == 0].focal_picked.mean()
        e["all_high_vs_all_low"] = (dd[(dd.high_rating == 1) & (dd.high_count == 1) & (dd.opt_title == 1)].focal_picked.mean()
                                    - dd[(dd.high_rating == 0) & (dd.high_count == 0) & (dd.opt_title == 0)].focal_picked.mean())
        e["slot1_vs_other_slots"] = dd[dd.focal_pos == 1].focal_picked.mean() - dd[dd.focal_pos != 1].focal_picked.mean()
        e["slot8_vs_other_slots"] = dd[dd.focal_pos == 8].focal_picked.mean() - dd[dd.focal_pos != 8].focal_picked.mean()
        sl = dd.groupby("focal_pos").focal_picked.mean()
        e["best_minus_worst_slot"] = sl.max() - sl.min()
        return e

    point = effects(d)
    boots = {k: [] for k in point}
    for _ in range(B):
        samp = RNG.choice(shelves, len(shelves), replace=True)
        dd = pd.concat([by[s] for s in samp])
        e = effects(dd)
        for k in e:
            boots[k].append(e[k])
    for k in point:
        out[k] = {"pp": float(100 * point[k]), "ci_pp": [100 * x for x in ci(boots[k])]}
    return out


def analyse_main(m):
    m = m.copy()
    res = {"n_trials": int(len(m)), "n_valid": int(m.choice.notna().sum()),
           "invalid_first_attempt": int((m.invalid > 0).sum()),
           "unresolved": int(m.choice.isna().sum())}
    m = m[m.choice.notna()].copy()
    m["focal_picked"] = (m.choice == m.focal_pos).astype(int)
    res["shelves"] = int(m.shelf_id.nunique())
    cells = (m.groupby(["model", "high_rating", "high_count", "opt_title"]).focal_picked
             .agg(["mean", "sum", "count"]).reset_index())
    cells.to_csv(os.path.join(RES, "seo5_v2_main_cells.csv"), index=False)
    pooled_cells = (m.groupby(["high_rating", "high_count", "opt_title"]).focal_picked
                    .agg(["mean", "sum", "count"]).reset_index())
    res["cells_pooled"] = [{**{k: int(r[k]) for k in ("high_rating", "high_count", "opt_title", "sum", "count")},
                            "share": float(r["mean"]), "ci": wilson(int(r["sum"]), int(r["count"]))}
                           for _, r in pooled_cells.iterrows()]
    res["cells_by_assistant"] = {mod: [{**{k: int(r[k]) for k in ("high_rating", "high_count", "opt_title", "sum", "count")},
                                        "share": float(r["mean"])} for _, r in g.iterrows()]
                                 for mod, g in cells.groupby("model")}
    res["focal_share_overall"] = {mod: float(g.focal_picked.mean()) for mod, g in m.groupby("model")}
    res["focal_share_overall"]["pooled"] = float(m.focal_picked.mean())
    res["ame"] = {"pooled": ame_table(m)}
    for mod, g in m.groupby("model"):
        res["ame"][mod] = ame_table(g)
    res["mixed_logit"] = {}
    for mod, g in m.groupby("model"):
        X, names = design_focal(g)
        res["mixed_logit"][mod] = fit_ri_logit(g.focal_picked.values.astype(float), X,
                                               g.shelf_id.values, names)
    X, names = design_focal(m, assistant_fe=True)
    res["mixed_logit"]["pooled"] = fit_ri_logit(m.focal_picked.values.astype(float), X,
                                                (m.shelf_id.astype(str) + "|" + m.model).values, names)
    X, names = design_focal(m, interactions=True, assistant_fe=True)
    res["mixed_logit"]["pooled_interactions"] = fit_ri_logit(
        m.focal_picked.values.astype(float), X, (m.shelf_id.astype(str) + "|" + m.model).values, names)
    Xa, na = design_focal(m, assistant_fe=True)
    extra, en = [], []
    for mod in sorted(m.model.unique())[1:]:
        for c in ("high_rating", "high_count", "opt_title"):
            extra.append(((m.model == mod) & (m[c] == 1)).values.astype(float)); en.append(f"{mod} x {c}")
    Xb = np.column_stack([Xa] + extra)
    grp = (m.shelf_id.astype(str) + "|" + m.model).values
    full = fit_ri_logit(m.focal_picked.values.astype(float), Xb, grp, na + en)
    lr = 2 * (full["loglik"] - res["mixed_logit"]["pooled"]["loglik"])
    res["assistant_heterogeneity_LR"] = {"chi2": float(lr), "df": len(en),
                                         "p": float(stats.chi2.sf(lr, len(en))),
                                         "interaction_coefs": {k: full["coef"][k] for k in en}}
    for v in res["mixed_logit"].values():
        v.pop("_theta", None)
    res["pa_logit"] = {}
    for mod, g in m.groupby("model"):
        X, names = design_focal(g)
        res["pa_logit"][mod] = fit_pa_logit(g.focal_picked.values.astype(float), X, g.shelf_id.values, names)
    X, names = design_focal(m, assistant_fe=True)
    res["pa_logit"]["pooled"] = fit_pa_logit(m.focal_picked.values.astype(float), X, m.shelf_id.values, names)
    X, names = design_focal(m, interactions=True, assistant_fe=True)
    res["pa_logit"]["pooled_interactions"] = fit_pa_logit(m.focal_picked.values.astype(float), X,
                                                          m.shelf_id.values, names)
    long = main_alt_long(m)
    feats = ["f_rating", "f_count", "f_title"] + [f"slot{k}" for k in range(2, 9)]
    res["conditional_logit"] = {}
    for mod, g in long.groupby("model"):
        res["conditional_logit"][mod] = fit_clogit(g, feats, "item", "trial", "shelf")
    res["conditional_logit_pooled"] = fit_clogit(long, feats, "item", "trial", "shelf")
    res["conditional_logit_pooled_slot_or_range"] = [
        min(res["conditional_logit_pooled"][f"slot{k}"]["OR"] for k in range(2, 9)),
        max(res["conditional_logit_pooled"][f"slot{k}"]["OR"] for k in range(2, 9))]
    res["chosen_slot_distribution"] = {}
    for mod, g in m.groupby("model"):
        cnt = np.bincount(g.choice.astype(int), minlength=9)[1:]
        chi = stats.chisquare(cnt)
        res["chosen_slot_distribution"][mod] = {"counts": cnt.tolist(), "chi2": float(chi.statistic),
                                                "p": float(chi.pvalue)}
    cnt = np.bincount(m.choice.astype(int), minlength=9)[1:]
    chi = stats.chisquare(cnt)
    res["chosen_slot_distribution"]["pooled"] = {"counts": cnt.tolist(), "chi2": float(chi.statistic),
                                                 "p": float(chi.pvalue)}
    fs = m.groupby("focal_pos").focal_picked.agg(["mean", "sum", "count"])
    res["focal_share_by_slot"] = {int(k): {"share": float(r["mean"]), "ci": wilson(int(r["sum"]), int(r["count"]))}
                                  for k, r in fs.iterrows()}
    hh = []
    for (s, mod), g in m.groupby(["shelf_id", "model"]):
        vc = g.picked_id.value_counts(normalize=True)
        hh.append({"shelf": s, "model": mod, "distinct": len(vc), "hhi": float((vc ** 2).sum())})
    hh = pd.DataFrame(hh)
    res["within_shelf_concentration"] = {
        mod: {"mean_distinct_listings_over_8_trials": float(g.distinct.mean()),
              "mean_hhi": float(g.hhi.mean())} for mod, g in hh.groupby("model")}
    w = m.pivot_table(index=["shelf_id", "condition"], columns="model", values="picked_id", aggfunc="first")
    res["agreement_same_trial"] = pairwise_agreement(w)
    res["fleiss_kappa_trial"] = fleiss_kappa_items(w)
    return res, m


def pairwise_agreement(w):
    out = {}
    for a, b in itertools.combinations(w.columns, 2):
        ok = w[[a, b]].dropna()
        out[f"{a} vs {b}"] = float((ok[a] == ok[b]).mean())
    return out


def fleiss_kappa_items(w):
    w = w.dropna()
    cats = sorted(set(w.values.ravel()))
    idx = {c: i for i, c in enumerate(cats)}
    n = w.shape[1]
    M = np.zeros((len(w), len(cats)))
    for r, row in enumerate(w.values):
        for v in row:
            M[r, idx[v]] += 1
    P_i = ((M ** 2).sum(1) - n) / (n * (n - 1))
    p_j = M.sum(0) / M.sum()
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe))


def analyse_position(p, shelves):
    res = {"n_trials": int(len(p)), "unresolved": int(p.choice.isna().sum()),
           "invalid_first_attempt": int((p.invalid > 0).sum())}
    p = p[p.choice.notna()].copy()
    w = p.pivot_table(index=["shelf_id", "model"], columns="direction", values="picked_id", aggfunc="first").dropna()
    ws = p.pivot_table(index=["shelf_id", "model"], columns="direction", values="choice", aggfunc="first").dropna()
    res["consistency"] = {}
    for mod in sorted(p.model.unique()):
        ww = w.xs(mod, level="model")
        k, n = int((ww.forward == ww.reverse).sum()), len(ww)
        res["consistency"][mod] = {"same_listing": k, "pairs": n, "rate": k / n, "ci": wilson(k, n)}
    k, n = int((w.forward == w.reverse).sum()), len(w)
    res["consistency"]["pooled"] = {"same_listing": k, "pairs": n, "rate": k / n, "ci": wilson(k, n)}
    inc = ws[w.forward != w.reverse]
    res["inconsistent_same_slot"] = int((inc.forward == inc.reverse).sum())
    res["inconsistent_mirror_slot_pairs"] = int(len(inc))
    res["chosen_slot_distribution"] = {}
    for mod, g in p.groupby("model"):
        cnt = np.bincount(g.choice.astype(int), minlength=9)[1:]
        res["chosen_slot_distribution"][mod] = {"counts": cnt.tolist(),
                                                "chi2": float(stats.chisquare(cnt).statistic),
                                                "p": float(stats.chisquare(cnt).pvalue)}
    cnt = np.bincount(p.choice.astype(int), minlength=9)[1:]
    res["chosen_slot_distribution"]["pooled"] = {"counts": cnt.tolist(),
                                                 "chi2": float(stats.chisquare(cnt).statistic),
                                                 "p": float(stats.chisquare(cnt).pvalue),
                                                 "first_slot_share": float(cnt[0] / cnt.sum()),
                                                 "first_slot_ci": wilson(int(cnt[0]), int(cnt.sum())),
                                                 "last_slot_share": float(cnt[-1] / cnt.sum())}
    wf = p[p.direction == "forward"].pivot_table(index="shelf_id", columns="model", values="picked_id", aggfunc="first")
    res["agreement_forward"] = pairwise_agreement(wf)
    res["fleiss_kappa_forward"] = fleiss_kappa_items(wf)
    hh, top = [], []
    for s, g in p.groupby("shelf_id"):
        vc = g.picked_id.value_counts(normalize=True)
        hh.append(float((vc ** 2).sum())); top.append(float(vc.iloc[0]))
    sim = []
    rr = np.random.default_rng(7)
    npk = int(p.groupby("shelf_id").size().median())
    for _ in range(5000):
        x = np.bincount(rr.integers(0, 8, npk), minlength=8) / npk
        sim.append((x ** 2).sum())
    res["natural_shelf_sov"] = {"mean_hhi": float(np.mean(hh)), "mean_top_listing_share": float(np.mean(top)),
                                "random_hhi_expected": float(np.mean(sim)),
                                "recommendations_per_shelf": npk, "shelves_where_one_listing_takes_all": int(sum(t == 1.0 for t in top)),
                                "shelves": len(top)}
    meta = {}
    for s in shelves:
        meta[s["focal"]["asin"]] = s["focal"] | {"title": s["focal"]["optimised_title"]}
        for c in s["competitors"]:
            meta[c["asin"]] = c
    rows = []
    for r in p.itertuples():
        order = json.loads(r.order)
        sub = [meta[a] for a in order]
        lp = np.log([x["price"] for x in sub]); lp = lp - lp.mean()
        for slot, (aid, x) in enumerate(zip(order, sub), 1):
            rows.append(dict(trial=f"{r.shelf_id}|{r.direction}|{r.model}", shelf=r.shelf_id, model=r.model,
                             chosen=int(r.choice == slot), rating=x["rating"],
                             log_count=np.log(x["n_ratings"]), rel_log_price=lp[slot - 1],
                             title_len100=len(x["title"]) / 100, first=int(slot == 1), last=int(slot == 8)))
    L = pd.DataFrame(rows)
    for c in ("rating", "log_count", "title_len100"):
        L[c] = L[c] - L.groupby("trial")[c].transform("mean")
    feats = ["rating", "log_count", "rel_log_price", "title_len100", "first", "last"]
    res["natural_shelf_clogit"] = {"pooled": clogit_attr(L, feats)}
    for mod, g in L.groupby("model"):
        res["natural_shelf_clogit"][mod] = clogit_attr(g, feats)
    return res


def clogit_attr(L, feats):
    X = L[feats].values.astype(float)
    g = pd.factorize(L.trial)[0]
    ch = L.chosen.values.astype(float)
    G = g.max() + 1

    def nll(b):
        u = X @ b
        mx = pd.Series(u).groupby(g).transform("max").values
        e = np.exp(u - mx)
        den = np.bincount(g, weights=e, minlength=G)
        return -np.sum(ch * (u - mx - np.log(den[g])))

    r = optimize.minimize(nll, np.zeros(len(feats)), method="BFGS")
    b = r.x
    u = X @ b
    e = np.exp(u - pd.Series(u).groupby(g).transform("max").values)
    pr = e / np.bincount(g, weights=e, minlength=G)[g]
    H = np.zeros((len(feats), len(feats)))
    for gi in range(G):
        idx = g == gi
        z, p_ = X[idx], pr[idx]
        zb = p_ @ z
        H += (z * p_[:, None]).T @ z - np.outer(zb, zb)
    S = pd.DataFrame(X * (ch - pr)[:, None]).groupby(L.shelf.values).sum().values
    Hi = np.linalg.inv(H)
    se = np.sqrt(np.diag(Hi @ S.T @ S @ Hi))
    return {f: {"b": float(b[i]), "se": float(se[i]), "OR": float(np.exp(b[i])),
                "OR_ci": [float(np.exp(b[i] - 1.96 * se[i])), float(np.exp(b[i] + 1.96 * se[i]))],
                "p": float(2 * stats.norm.sf(abs(b[i] / se[i])))} for i, f in enumerate(feats)} | \
        {"n_choice_sets": int(G)}


GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
TOK = re.compile(r"[a-z0-9]+")


def lexical_pick(query, titles, rng):
    q = set(TOK.findall(query.lower()))
    sc = []
    for t in titles:
        tt = set(TOK.findall(t.lower()))
        sc.append(len(q & tt) / (len(q) or 1))
    mx = max(sc)
    best = [i for i, s in enumerate(sc) if s == mx]
    return best[int(rng.integers(len(best)))]


def poisson_binomial_sf(ps, k):
    dp = np.zeros(len(ps) + 1); dp[0] = 1
    for p in ps:
        dp[1:] = dp[1:] * (1 - p) + dp[:-1] * p
        dp[0] *= 1 - p
    return float(dp[k:].sum())


def analyse_esci(e, sample):
    qs = {q["query_id"]: q for q in sample}
    res = {"n_trials": int(len(e)), "unresolved": int(e.choice.isna().sum()),
           "invalid_first_attempt": int((e.invalid > 0).sum())}
    e = e[e.choice.notna()].copy()
    labs = [c["label"] for q in sample for c in q["candidates"]]
    res["queries"] = len(sample)
    res["candidates"] = len(labs)
    res["candidate_label_counts"] = pd.Series(labs).value_counts().to_dict()
    pE = {qid: np.mean([c["label"] == "E" for c in q["candidates"]]) for qid, q in qs.items()}
    res["candidate_exact_share"] = float(np.mean([l == "E" for l in labs]))
    res["mean_query_exact_share"] = float(np.mean(list(pE.values())))
    res["per_assistant"] = {}
    for mod, g in list(e.groupby("model")) + [("pooled", e)]:
        nE = int((g.picked_label == "E").sum())
        ps = [pE[q] for q in g.query_id]
        boots = []
        qids = g.query_id.unique()
        byq = {q: gg for q, gg in g.groupby("query_id")}
        for _ in range(B):
            s = RNG.choice(qids, len(qids), replace=True)
            dd = pd.concat([byq[x] for x in s])
            boots.append((dd.picked_label == "E").mean())
        res["per_assistant"][mod] = {
            "picks": int(len(g)), "label_counts": g.picked_label.value_counts().to_dict(),
            "exact_share": nE / len(g), "exact_share_ci": ci(boots),
            "expected_exact_random": float(np.sum(ps)),
            "p_poisson_binomial": poisson_binomial_sf(ps, nE),
            "mean_gain": float(g.picked_label.map(GAIN).mean()),
            "exact_share_small_version": float((g[g.query_id.map(lambda q: qs[q]["small_version"]) == 1]
                                                .picked_label == "E").mean()),
        }
    rr = np.random.default_rng(11)
    lex = []
    for q in sample:
        i = lexical_pick(q["query"], [c["title"] for c in q["candidates"]], rr)
        lex.append(q["candidates"][i]["label"])
    lex = pd.Series(lex)
    res["lexical_baseline"] = {"exact_share": float((lex == "E").mean()),
                               "label_counts": lex.value_counts().to_dict(),
                               "mean_gain": float(lex.map(GAIN).mean())}
    res["random_baseline_mean_gain"] = float(np.mean([np.mean([GAIN[c["label"]] for c in q["candidates"]])
                                                     for q in sample]))
    res["small_version_queries"] = int(sum(q["small_version"] for q in sample))
    lexd = {q["query_id"]: int(l == "E") for q, l in zip(sample, lex)}
    res["vs_lexical_mcnemar"] = {}
    for mod, g in e.groupby("model"):
        a = (g.picked_label == "E").astype(int).values
        b = g.query_id.map(lexd).values
        n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
        res["vs_lexical_mcnemar"][mod] = {"llm_only_exact": n10, "lexical_only_exact": n01,
                                          "p_exact": float(stats.binomtest(n10, n10 + n01).pvalue) if n10 + n01 else None}
    w = e.pivot_table(index="query_id", columns="model", values="picked_id", aggfunc="first")
    res["agreement_identity"] = pairwise_agreement(w)
    res["fleiss_kappa_identity"] = fleiss_kappa_items(w)
    allE = w.dropna().index[(e.pivot_table(index="query_id", columns="model", values="picked_label",
                                           aggfunc="first").dropna() == "E").all(axis=1)]
    res["queries_all_three_exact"] = int(len(allE))
    return res


def call_audit():
    con = sqlite3.connect(os.path.join(RES, "cache_v2.sqlite3"))
    rows = con.execute("SELECT run_tag, model, COUNT(*), SUM(ok), MIN(ts), MAX(ts) FROM calls GROUP BY run_tag, model").fetchall()
    con.close()
    return {"by_tag_model": [dict(run_tag=r[0], model=r[1], attempts=r[2], ok=r[3], first=r[4], last=r[5])
                             for r in rows],
            "total_attempts": int(sum(r[2] for r in rows)), "total_ok": int(sum(r[3] for r in rows))}


def _main():
    shelves = json.load(open(os.path.join(DATA, "seo5_shelves.json")))
    sample = json.load(open(os.path.join(DATA, "seo5_esci_sample.json")))["queries"]
    m = pd.read_csv(os.path.join(RES, "raw_main.csv"))
    p = pd.read_csv(os.path.join(RES, "raw_position.csv"))
    e = pd.read_csv(os.path.join(RES, "raw_esci.csv"))
    used = sorted(m.shelf_id.unique())
    sh = [s for s in shelves["shelves"] if s["shelf_id"] in used]
    out = {"design": {"assistants": sorted(m.model.unique()), "temperature": 0.0,
                      "levels": {"rating": [4.0, 4.7], "n_ratings": [27, 2430]},
                      "shelves": len(used), "shelf_size": 8,
                      "source_rows": shelves["meta"]["source_rows"],
                      "eligible_rows": shelves["meta"]["eligible_rows"],
                      "competitor_rating_range": [min(c["rating"] for s in sh for c in s["competitors"]),
                                                  max(c["rating"] for s in sh for c in s["competitors"])],
                      "competitor_rating_median": float(np.median([c["rating"] for s in sh for c in s["competitors"]])),
                      "competitor_count_median": float(np.median([c["n_ratings"] for s in sh for c in s["competitors"]])),
                      "competitor_count_range": [min(c["n_ratings"] for s in sh for c in s["competitors"]),
                                                 max(c["n_ratings"] for s in sh for c in s["competitors"])],
                      "plain_title_chars_median": float(np.median([len(s["focal"]["plain_title"]) for s in sh])),
                      "opt_title_chars_median": float(np.median([len(s["focal"]["optimised_title"]) for s in sh])),
                      "focal_real_rating_median": float(np.median([s["focal"]["rating"] for s in sh])),
                      "focal_real_count_median": float(np.median([s["focal"]["n_ratings"] for s in sh])),
                      "share_competitors_rated_above_4_7": float(np.mean([c["rating"] > 4.7 for s in sh for c in s["competitors"]])),
                      "share_competitors_rated_below_4_0": float(np.mean([c["rating"] < 4.0 for s in sh for c in s["competitors"]])),
                      "share_competitors_count_above_2430": float(np.mean([c["n_ratings"] > 2430 for s in sh for c in s["competitors"]])),
                      "share_competitors_count_below_27": float(np.mean([c["n_ratings"] < 27 for s in sh for c in s["competitors"]])),
                      }}
    out["main"], mm = analyse_main(m)
    out["position"] = analyse_position(p, sh)
    out["esci"] = analyse_esci(e, sample)
    mm = mm.copy()
    rev = {}
    feats = ["f_rating", "f_count", "f_title"] + [f"slot{k}" for k in range(2, 9)]
    Lfull = long_with_ref(mm, restrict=False)
    rev["clogit_lambda_sensitivity"] = {}
    for lam in (0.01, 0.1, 1.0):
        fit = fit_clogit_ref(Lfull, feats, ridge=lam)
        rev["clogit_lambda_sensitivity"][str(lam)] = {k: fit["coef"][k] for k in ("f_rating", "f_count", "f_title", "slot8")}
    Lr = long_with_ref(mm, restrict=True)
    fit0 = fit_clogit_ref(Lr, feats, ridge=0.0)
    rev["clogit_unpenalised_restricted"] = {k: v for k, v in fit0.items() if k != "V"}
    rev["clogit_unpenalised_restricted"]["groups_kept"] = int(Lr.group.nunique())
    rev["clogit_unpenalised_restricted"]["groups_total"] = int(mm.groupby(["model", "shelf_id"]).ngroups)
    rev["lever_comparison_log_odds"] = lever_comparison(fit0, feats)
    rev["clogit_unpenalised_by_assistant"] = {}
    for mod, g in Lr.groupby("model"):
        f1 = fit_clogit_ref(g, feats, ridge=0.0)
        rev["clogit_unpenalised_by_assistant"][mod] = {k: f1["coef"][k] for k in ("f_rating", "f_count", "f_title", "slot8")}
        rev["clogit_unpenalised_by_assistant"][mod]["at_bound"] = f1["at_bound"]
    rev["slot_contrasts"] = slot_contrasts(mm)
    rev["slot_contrasts_by_assistant"] = {mod: slot_contrasts(g) for mod, g in mm.groupby("model")}
    rev["structural_zeros"] = structural_zeros(mm, sh)
    rev["interaction_rating_count_pp"] = interaction_pp(mm)
    rev["rationale_coding"] = rationale_coding(mm)
    if os.path.exists(os.path.join(RES, "raw_noise.csv")):
        rev["noise_floor"] = noise_floor(p, pd.read_csv(os.path.join(RES, "raw_noise.csv")))
    rev["rule_benchmarks"] = rule_benchmarks(p[p.choice.notna()], sh)
    lc = [np.log(c["n_ratings"]) for s_ in sh for c in s_["competitors"]] + [np.log(s_["focal"]["n_ratings"]) for s_ in sh]
    sd_lc = float(np.std(lc))
    nc = out["position"]["natural_shelf_clogit"]["pooled"]
    rev["natural_shelf_scaled"] = {"sd_log_count": sd_lc,
                                   "OR_per_0.1_star": float(np.exp(0.1 * nc["rating"]["b"])),
                                   "OR_per_0.1_star_ci": [float(np.exp(0.1 * (nc["rating"]["b"] - 1.96 * nc["rating"]["se"]))),
                                                          float(np.exp(0.1 * (nc["rating"]["b"] + 1.96 * nc["rating"]["se"])))],
                                   "OR_per_sd_log_count": float(np.exp(sd_lc * nc["log_count"]["b"])),
                                   "OR_per_sd_log_count_ci": [float(np.exp(sd_lc * (nc["log_count"]["b"] - 1.96 * nc["log_count"]["se"]))),
                                                              float(np.exp(sd_lc * (nc["log_count"]["b"] + 1.96 * nc["log_count"]["se"])))]}
    eb = esci_extra_baselines(sample)
    ee = e[e.choice.notna()]
    qorder = [q["query_id"] for q in sample]
    embd = dict(zip(qorder, [int(l == "E") for l in eb.pop("_emb_labels")]))
    bmd = dict(zip(qorder, [int(l == "E") for l in eb.pop("_bm25_labels")]))
    eb["vs_embedding_mcnemar"] = {}
    eb["vs_bm25_mcnemar"] = {}
    for mod, g in ee.groupby("model"):
        a_ = (g.picked_label == "E").astype(int).values
        for name, dd in (("vs_embedding_mcnemar", embd), ("vs_bm25_mcnemar", bmd)):
            b_ = g.query_id.map(dd).values
            n10, n01 = int(((a_ == 1) & (b_ == 0)).sum()), int(((a_ == 0) & (b_ == 1)).sum())
            eb[name][mod] = {"llm_only": n10, "baseline_only": n01,
                             "p": float(stats.binomtest(n10, n10 + n01).pvalue) if n10 + n01 else None}
    rev["esci_extra"] = eb
    out["revision"] = rev
    pl = out["main"]["pa_logit"]["pooled"]["coef"]
    fam = {"H1_esci_exact_vs_random": out["esci"]["per_assistant"]["pooled"]["p_poisson_binomial"],
           "H2_high_rating": pl["High rating (4.7 vs 4.0)"]["p"],
           "H3_high_count": pl["High rating count (2,430 vs 27)"]["p"],
           "H4_optimised_title": pl["Optimised title"]["p"],
           "H5_chosen_slot_randomisation": max(rev["slot_contrasts"]["randomisation_test"]["p"], 1 / 5001)}
    out["holm_confirmatory"] = {"raw": fam, "adjusted": holm(fam)}
    fam2 = {}
    for mod, r in out["main"]["pa_logit"].items():
        if mod.startswith("pooled"):
            continue
        for c in ("High rating (4.7 vs 4.0)", "High rating count (2,430 vs 27)", "Optimised title"):
            fam2[f"{mod} | {c}"] = r["coef"][c]["p"]
    out["holm_assistant_levers"] = {"raw": fam2, "adjusted": holm(fam2)}
    out["calls"] = call_audit()
    with open(os.path.join(RES, "seo5_v2_stats.json"), "w") as f:
        json.dump(out, f, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
    print(json.dumps(out, indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))[:6000])


def fit_clogit_ref(df_alt, feat_cols, ridge=0.0):
    fe_items = sorted(df_alt.loc[df_alt.is_ref == 0, "item"].unique())
    fe_index = {it: j for j, it in enumerate(fe_items)}
    Xf = df_alt[feat_cols].values.astype(float)
    nfe, k = len(fe_items), len(feat_cols)
    fe_col = np.array([fe_index.get(v, -1) if r == 0 else -1
                       for v, r in zip(df_alt["item"].values, df_alt["is_ref"].values)])
    g = pd.factorize(df_alt["trial"])[0]
    G = g.max() + 1
    ch = df_alt["chosen"].values.astype(float)

    def util(theta):
        return Xf @ theta[:k] + np.where(fe_col >= 0, theta[k:][np.clip(fe_col, 0, None)], 0.0)

    def probs(theta):
        u = util(theta)
        mx = pd.Series(u).groupby(g).transform("max").values
        e = np.exp(u - mx)
        return e / np.bincount(g, weights=e, minlength=G)[g]

    def f(theta):
        return -np.sum(ch * np.log(probs(theta) + 1e-300)) + ridge * np.sum(theta[k:] ** 2)

    def grad(theta):
        r = ch - probs(theta)
        ga = np.bincount(fe_col[fe_col >= 0], weights=r[fe_col >= 0], minlength=nfe)
        return -np.concatenate([Xf.T @ r, ga]) + np.concatenate([np.zeros(k), 2 * ridge * theta[k:]])

    res = optimize.minimize(f, np.zeros(k + nfe), jac=grad, method="L-BFGS-B",
                            bounds=[(-25, 25)] * (k + nfe), options={"maxiter": 20000, "gtol": 1e-8})
    th = res.x
    Z = np.zeros((len(df_alt), k + nfe)); Z[:, :k] = Xf
    rows = np.where(fe_col >= 0)[0]; Z[rows, k + fe_col[rows]] = 1.0
    pr = probs(th)
    Zp = Z * pr[:, None]; ZB = np.zeros((G, Z.shape[1])); np.add.at(ZB, g, Zp)
    H = Z.T @ Zp - ZB.T @ ZB
    H[k:, k:] += 2 * ridge * np.eye(nfe)
    S = pd.DataFrame(Z * (ch - pr)[:, None]).groupby(df_alt["shelf"].values).sum().values
    Hi = np.linalg.pinv(H)
    V = (Hi @ S.T @ S @ Hi)[:k, :k]
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    coef = {nm: {"b": float(th[i]), "se": float(se[i]), "OR": float(np.exp(th[i])),
                 "OR_ci": [float(np.exp(th[i] - 1.96 * se[i])), float(np.exp(th[i] + 1.96 * se[i]))],
                 "p": float(2 * stats.norm.sf(abs(th[i] / se[i]))) if se[i] > 0 else None}
            for i, nm in enumerate(feat_cols)}
    at_bound = bool(np.any(np.abs(th) > 24.9))
    return {"coef": coef, "V": V.tolist(), "converged": bool(res.success), "at_bound": at_bound,
            "n_trials": int(G), "n_rows": int(len(df_alt)), "n_fe": int(nfe)}


def long_with_ref(m, restrict):
    L = main_alt_long(m)
    L["group"] = L.model + "|" + L.shelf.astype(str)
    if restrict:
        chosen_items = L[L.chosen == 1].groupby("group").item.apply(set)
        keep_groups = chosen_items[chosen_items.apply(len) >= 2].index
        L = L[L.group.isin(keep_groups)]
        L = L[[it in chosen_items[gp] for it, gp in zip(L.item, L.group)]].copy()
    ref = {}
    for gp, items in L.groupby("group").item:
        u = sorted(set(items))
        foc = [x for x in u if x.endswith("|F")]
        ref[gp] = foc[0] if foc else u[0]
    L["is_ref"] = [int(ref[gp] == it) for gp, it in zip(L.group, L.item)]
    L["last2"] = L.slot7 + L.slot8
    return L


def lever_comparison(fit, feats):
    b = np.array([fit["coef"][f]["b"] for f in feats])
    V = np.array(fit["V"])
    idx = {f: i for i, f in enumerate(feats)}
    levers = {"rating": ("f_rating", 1), "count": ("f_count", 1), "title": ("f_title", 1),
              "slot1_vs_slot8": ("slot8", -1)}
    est = {k: float(s * b[idx[f]]) for k, (f, s) in levers.items()}
    out = {"log_odds": {}, "differences": {}}
    for k, (f, s) in levers.items():
        se = float(np.sqrt(V[idx[f], idx[f]]))
        out["log_odds"][k] = {"b": est[k], "ci": [est[k] - 1.96 * se, est[k] + 1.96 * se]}
    for a, c in itertools.combinations(levers, 2):
        fa, sa = levers[a]; fc, sc = levers[c]
        w = np.zeros(len(feats)); w[idx[fa]] += sa; w[idx[fc]] -= sc
        d = float(w @ b); se = float(np.sqrt(w @ V @ w))
        out["differences"][f"{a} - {c}"] = {"diff": d, "ci": [d - 1.96 * se, d + 1.96 * se],
                                             "p": float(2 * stats.norm.sf(abs(d / se)))}
    return out


def slot_contrasts(m):
    shelves = m.shelf_id.unique()
    by = {s: g for s, g in m.groupby("shelf_id")}

    def stat(dd):
        n = len(dd); c = np.bincount(dd.choice.astype(int), minlength=9)[1:] / n
        return {"slot1_minus_slot8_pp": 100 * (c[0] - c[7]),
                "last2_minus_first6_pp": 100 * (c[6:].mean() - c[:6].mean())}

    pt = stat(m); bs = {k: [] for k in pt}
    for _ in range(B):
        dd = pd.concat([by[s] for s in RNG.choice(shelves, len(shelves), replace=True)])
        for k, v in stat(dd).items():
            bs[k].append(v)
    out = {k: {"pp": float(v), "ci": ci(bs[k])} for k, v in pt.items()}
    rr = np.random.default_rng(99)
    obs = np.bincount(m.choice.astype(int), minlength=9)[1:]
    chi_obs = float(((obs - obs.mean()) ** 2 / obs.mean()).sum())
    foc = (m.choice == m.focal_pos).values
    fpos = m.focal_pos.values.astype(int)
    sid = m.shelf_id.values.astype(int)
    n = len(m)
    null = np.empty(5000)
    for d in range(5000):
        fs = (rr.integers(0, 8, n) + sid) % 8 + 1
        r = rr.integers(0, 7, n) + 1
        cs = np.where(r >= fpos, r + 1, r)
        sl = np.where(foc, fs, cs)
        c = np.bincount(sl, minlength=9)[1:]
        null[d] = ((c - c.mean()) ** 2 / c.mean()).sum()
    out["randomisation_test"] = {"chi2_obs": chi_obs, "p": float((np.array(null) >= chi_obs).mean()),
                                 "draws": 5000}
    return out


def structural_zeros(m, shelves):
    fp = m.groupby(["shelf_id", "model"]).focal_picked.sum().unstack()
    any_shelf = fp.sum(axis=1)
    comp = any_shelf[any_shelf > 0].index
    res = {"shelves_focal_never_chosen_any_assistant": int((any_shelf == 0).sum()),
           "shelves": int(len(any_shelf)),
           "pairs_focal_never_chosen": int((fp.values == 0).sum()), "pairs": int(fp.size),
           "focal_picks_per_pair_distribution": {int(k): int(v) for k, v in
                                                 pd.Series(fp.values.ravel()).value_counts().sort_index().items()},
           "competitive_shelves": int(len(comp))}
    mc = m[m.shelf_id.isin(comp)]
    res["ame_competitive_shelves"] = ame_table(mc)
    res["focal_share_competitive"] = float(mc.focal_picked.mean())
    meta = {}
    for s in shelves:
        prices = [s["focal"]["price"]] + [c["price"] for c in s["competitors"]]
        ratings = [c["rating"] for c in s["competitors"]]
        meta[s["shelf_id"]] = {"price_rank": int(1 + sum(p < s["focal"]["price"] for p in prices[1:])),
                               "real_rating": s["focal"]["rating"],
                               "rating_vs_comp_median": s["focal"]["rating"] - float(np.median(ratings))}
    m = m.copy()
    m["cheap_half"] = m.shelf_id.map(lambda k: meta[k]["price_rank"] <= 4)
    m["real_rating_high"] = m.shelf_id.map(lambda k: meta[k]["rating_vs_comp_median"] >= 0)
    het = {}
    for col, lab in (("cheap_half", ("dearer half", "cheaper half")),
                     ("real_rating_high", ("real rating below shelf median", "real rating at or above shelf median"))):
        for v, name in zip((False, True), lab):
            g = m[m[col] == v]
            het[name] = {"shelves": int(g.shelf_id.nunique()),
                         "competitive_shelves": int(len(set(g.shelf_id) & set(comp))),
                         "ame": ame_table(g)}
    res["heterogeneity"] = het
    return res


def interaction_pp(m):
    shelves = m.shelf_id.unique(); by = {s: g for s, g in m.groupby("shelf_id")}

    def st(dd):
        p = dd.groupby(["high_rating", "high_count"]).focal_picked.mean()
        return 100 * ((p[(1, 1)] - p[(0, 1)]) - (p[(1, 0)] - p[(0, 0)]))

    bs = [st(pd.concat([by[s] for s in RNG.choice(shelves, len(shelves), replace=True)])) for _ in range(B)]
    return {"pp": float(st(m)), "ci": ci(bs)}


def noise_floor(p, nz):
    fw = p[p.direction == "forward"][["shelf_id", "model", "picked_id"]].rename(columns={"picked_id": "fwd"})
    out = {}
    for arm, g in nz.groupby("arm"):
        j = g.merge(fw, on=["shelf_id", "model"])
        res = {}
        for mod, gg in list(j.groupby("model")) + [("pooled", j)]:
            k, n = int((gg.picked_id == gg.fwd).sum()), len(gg)
            res[mod] = {"same": k, "n": n, "rate": k / n, "ci": wilson(k, n)}
        out[arm] = res
        out[arm + "_unresolved"] = int(g.choice.isna().sum())
    return out


def rule_benchmarks(p, shelves):
    meta = {}
    for s in shelves:
        meta[s["focal"]["asin"]] = s["focal"]
        for c in s["competitors"]:
            meta[c["asin"]] = c
    agree = {"highest_rating": [], "rating_x_logcount": []}
    for r in p.itertuples():
        ids = json.loads(r.order)
        rat = [(meta[a]["rating"], meta[a]["n_ratings"]) for a in ids]
        best_r = max(range(8), key=lambda i: (rat[i][0], rat[i][1]))
        best_rc = max(range(8), key=lambda i: rat[i][0] * np.log10(rat[i][1]))
        agree["highest_rating"].append(int(ids[best_r] == r.picked_id))
        agree["rating_x_logcount"].append(int(ids[best_rc] == r.picked_id))
    return {"share_of_recommendations_matching_rule": {k: float(np.mean(v)) for k, v in agree.items()},
            "rule_hhi": 1.0, "note": "deterministic rules give the same pick in both orders (HHI = 1 per shelf)"}


def esci_extra_baselines(sample):
    import math
    rr = np.random.default_rng(11)
    docs = [TOK.findall(c["title"].lower()) for q in sample for c in q["candidates"]]
    N = len(docs); avgdl = np.mean([len(d) for d in docs])
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    def bm25(q, d, k1=1.2, b=0.75):
        sc = 0.0
        for t in set(q):
            if t not in df:
                continue
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            tf = d.count(t)
            sc += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        return sc
    bm, em = [], []
    from sentence_transformers import SentenceTransformer
    import glob
    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/"))[0]
    model = SentenceTransformer(snap, device="cpu")
    for q in sample:
        qt = TOK.findall(q["query"].lower())
        sc = [bm25(qt, TOK.findall(c["title"].lower())) for c in q["candidates"]]
        mx = max(sc); best = [i for i, s in enumerate(sc) if s == mx]
        bm.append(q["candidates"][best[int(rr.integers(len(best)))]]["label"])
        E = model.encode([q["query"]] + [c["title"] for c in q["candidates"]], normalize_embeddings=True)
        em.append(q["candidates"][int(np.argmax(E[1:] @ E[0]))]["label"])
    small = [q for q in sample if q["small_version"] == 1]
    out = {}
    for name, labs in (("bm25", bm), ("embedding_minilm", em)):
        s = pd.Series(labs)
        out[name] = {"exact_share": float((s == "E").mean()), "mean_gain": float(s.map(GAIN).mean()),
                     "label_counts": s.value_counts().to_dict()}
    out["random_exact_share_small_queries"] = float(np.mean([np.mean([c["label"] == "E" for c in q["candidates"]]) for q in small]))
    out["n_small"] = len(small)
    out["_bm25_labels"] = bm
    out["_emb_labels"] = em
    return out


RATIONALE = {"rating": r"\b\d\.\d\b|rating|rated|stars?\b", "rating_count": r"review|ratings\b|\d,\d{3}|\bbuyers\b|popular",
             "price": r"\$|price|value|budget|afford|cheap|cost", "brand": r"brand|trusted|reputable|known"}


def rationale_coding(m):
    out = {}
    for k, rx in RATIONALE.items():
        out[k] = float(m.reason.fillna("").str.contains(rx, case=False, regex=True).mean())
    fp = m[m.focal_picked == 1]
    out["focal_picks_high_count_mention_count"] = float(fp[fp.high_count == 1].reason.str.contains(
        RATIONALE["rating_count"], case=False, regex=True).mean())
    out["n"] = int(len(m))
    return out


if __name__ == "__main__":
    _main()
