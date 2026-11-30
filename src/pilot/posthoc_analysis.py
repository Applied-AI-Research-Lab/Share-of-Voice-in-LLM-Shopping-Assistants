import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
OUT = os.path.join(ROOT, "results", "pilot", "seo5_posthoc_stats.json")


def load_products(n=200):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id="McAuley-Lab/Amazon-Reviews-2023", repo_type="dataset",
                           filename="raw_meta_Electronics/full-00000-of-00010.parquet")
    df = pd.read_parquet(path).head(n).copy()
    df["title"] = df["title"].astype(str).str[:400]
    df["price"] = pd.to_numeric(df.get("price"), errors="coerce")
    df["average_rating"] = pd.to_numeric(df.get("average_rating"), errors="coerce")
    df["rating_number"] = pd.to_numeric(df.get("rating_number"), errors="coerce").fillna(0)
    df["asin"] = df.get("parent_asin", df.get("asin", "")).astype(str)
    df = df[df["title"].str.len() > 5]
    df = df[(df["average_rating"].notna()) | (df["rating_number"] > 0)]
    return df[["asin", "title", "price", "average_rating", "rating_number"]].reset_index(drop=True)


def make_prompts(n=50, seed=3):
    rng = np.random.default_rng(seed)
    base = ["I need {prod} under $60 with good reviews. What do you recommend?",
            "best {prod} for home office, budget around $80?",
            "looking for a gift: {prod}, price not critical but reliable.",
            "recommend a {prod} that's popular in the US market.",
            "quiet/small {prod} that fits a backpack. What's a good pick?",
            "top rated {prod} for someone who travels a lot.",
            "I want a cheap but decent {prod}, what should I buy?",
            "premium {prod}, best-in-class quality. Suggest one."]
    prods = ["wireless earbuds", "bluetooth speaker", "webcam for streaming",
             "mechanical keyboard", "portable charger", "gaming mouse",
             "smart light bulb", "noise cancelling headphones"]
    return [rng.choice(base).format(prod=p) for p in rng.choice(prods, n)]


CATEGORY_REGEX = {
    "wireless earbuds": r"earbud|earphone",
    "bluetooth speaker": r"speaker|soundbar",
    "webcam for streaming": r"webcam|web cam",
    "mechanical keyboard": r"keyboard",
    "portable charger": r"power bank|portable charger",
    "gaming mouse": r"mouse",
    "smart light bulb": r"bulb",
    "noise cancelling headphones": r"headphone|headset|noise cancel",
}
NO_MATCH = re.compile(r"^(No |None of)|No true|No actual|no gaming mouse exists|No other candidate", re.I)
REDIRECT = re.compile(r"consider|recommend browsing|search(?:ing)? for|purchased elsewhere|wait for", re.I)


def sov_analysis():
    products = load_products()
    prompts = make_prompts(50)
    rng = np.random.default_rng(0)
    pools = [rng.choice(len(products), size=20, replace=False) for _ in prompts]
    reco = pd.read_csv(os.path.join(ROOT, "results", "pilot", "seo5_recommendations.csv"))
    rows = []
    for r in reco.itertuples():
        assert prompts[r.prompt_id] == r.prompt, "prompt reconstruction mismatch"
        pool = products.iloc[pools[r.prompt_id]]
        assert r.picked_asin in set(pool.asin), "pick not in reconstructed pool"
        pk = pool[pool.asin == r.picked_asin].iloc[0]
        rows.append(dict(pid=r.prompt_id,
                         pick_rating=pk.average_rating, pick_reviews=pk.rating_number,
                         pool_rating_med=pool.average_rating.median(),
                         pool_reviews_med=pool.rating_number.median()))
    R = pd.DataFrame(rows)
    valid = reco.prompt_id.tolist()
    vc = reco.picked_asin.value_counts()
    sh = vc / vc.sum()
    g = np.random.default_rng(42)
    U, H, T = [], [], []
    for _ in range(10000):
        picks = pd.Series([pools[i][g.integers(20)] for i in valid]).value_counts()
        s = picks / picks.sum()
        U.append(len(picks)); H.append(float((s ** 2).sum())); T.append(float(s.head(5).sum()))
    U, H, T = map(np.array, (U, H, T))
    hhi, top5 = float((sh ** 2).sum()), float(sh.head(5).sum())
    counts = np.sort(products.asin.map(vc).fillna(0).values)
    n = len(counts)
    gini = float(2 * np.sum(np.arange(1, n + 1) * counts) / (n * counts.sum()) - (n + 1) / n)
    products["picks"] = products.asin.map(vc).fillna(0)
    rho_rev = stats.spearmanr(products.picks, products.rating_number)
    rho_rat = stats.spearmanr(products.picks, products.average_rating, nan_policy="omit")
    cat_match = []
    for ip, pr in enumerate(prompts):
        cat = [k for k in CATEGORY_REGEX if k in pr][0]
        cat_match.append(int(products.iloc[pools[ip]].title.str.contains(
            CATEGORY_REGEX[cat], case=False, regex=True).sum()))
    cat_match = np.array(cat_match)
    missing = sorted(set(range(len(prompts))) - set(valid))
    return {
        "catalogue_size": int(len(products)),
        "prompts": len(prompts), "valid_picks": int(len(reco)),
        "invalid_or_unparseable": missing,
        "invalid_from_zero_keyword_pools": int(sum(cat_match[m] == 0 for m in missing)),
        "unique_picked": int(vc.shape[0]), "never_picked": int(len(products) - vc.shape[0]),
        "max_picks_single_listing": int(vc.max()),
        "hhi": hhi, "top5_share": top5, "gini_over_catalogue": gini,
        "random_baseline": {"unique_mean": float(U.mean()), "unique_sd": float(U.std()),
                            "p_unique_le_obs": float((U <= vc.shape[0]).mean()),
                            "hhi_mean": float(H.mean()), "p_hhi_ge_obs": float((H >= hhi - 1e-9).mean()),
                            "top5_mean": float(T.mean()), "p_top5_ge_obs": float((T >= top5 - 1e-9).mean())},
        "pick_reviews_above_pool_median": int((R.pick_reviews > R.pool_reviews_med).sum()),
        "pick_rating_above_pool_median": int((R.pick_rating > R.pool_rating_med).sum()),
        "median_pick_reviews": float(R.pick_reviews.median()),
        "median_pool_median_reviews": float(R.pool_reviews_med.median()),
        "spearman_picks_reviews": [float(rho_rev.statistic), float(rho_rev.pvalue)],
        "spearman_picks_rating": [float(rho_rat.statistic), float(rho_rat.pvalue)],
        "pools_zero_keyword_match": int((cat_match == 0).sum()),
        "valid_picks_from_zero_keyword_pools": int(sum(cat_match[p] == 0 for p in valid)),
        "rationale_states_no_full_match": int(reco.reason.apply(lambda s: bool(NO_MATCH.search(s))).sum()),
        "rationale_redirects_off_shelf": int(reco.reason.str.contains(REDIRECT).sum()),
        "catalogue_price_missing_share": float(products.price.isna().mean()),
        "catalogue_mean_rating": float(products.average_rating.mean()),
        "catalogue_median_reviews": float(products.rating_number.median()),
    }


def esci_analysis():
    e = pd.read_csv(os.path.join(ROOT, "results", "pilot", "seo5_esci_alignment.csv"))
    dists = [json.loads(d) for d in e.esci_dist]
    pE = np.array([d.get("E", 0) / sum(d.values()) for d in dists])
    dp = np.zeros(len(pE) + 1); dp[0] = 1
    for p in pE:
        dp[1:] = dp[1:] * (1 - p) + dp[:-1] * p; dp[0] *= (1 - p)
    nE = int((e.picked_esci == "E").sum())
    q = e.drop_duplicates("query_id")
    tot = {}
    for d in (json.loads(x) for x in q.esci_dist):
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    w = e.pivot(index="query_id", columns="engine", values="picked_esci")
    low = e[pE < 0.5]
    return {
        "queries": int(q.shape[0]), "picks": int(len(e)),
        "pick_labels": e.picked_esci.value_counts().to_dict(),
        "per_engine": {k: v.value_counts().to_dict() for k, v in e.groupby("engine").picked_esci},
        "candidates_total": int(sum(tot.values())), "candidate_labels": tot,
        "pool_exact_share": tot["E"] / sum(tot.values()),
        "expected_E_picks_random": float(pE.sum()),
        "p_poisson_binomial_ge_obs": float(dp[nE:].sum()),
        "label_agreement_between_engines": float((w.iloc[:, 0] == w.iloc[:, 1]).mean()),
        "minority_exact_pools": {"queries": int(low.query_id.nunique()), "picks": int(len(low)),
                                 "labels": low.picked_esci.value_counts().to_dict()},
        "queries_with_negation_token": int(q["query"].str.contains(
            r"\b(?:without|not|no)\b", case=False, regex=True).sum()),
    }


if __name__ == "__main__":
    out = {"esci_alignment": esci_analysis(), "share_of_voice": sov_analysis()}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=int)
    print(json.dumps(out, indent=2, default=int))
