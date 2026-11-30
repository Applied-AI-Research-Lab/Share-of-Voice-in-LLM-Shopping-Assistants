import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ollama_cloud import FAST_MODEL, chat_json

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "pilot")
DATADIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(DATADIR, exist_ok=True)

EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
AMAZON_META_ELEC = ("McAuley-Lab/Amazon-Reviews-2023",
                    "raw/meta_categories/raw_meta_Electronics.jsonl")


def make_demo_products(n: int = 40, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = ["SoundWave", "Lumira", "Nordica", "Vortex", "KiteFly", "AuraSound"]
    products = ["wireless earbuds", "bluetooth speaker", "noise cancelling headphones",
                "usb-c hub", "webcam 1080p", "portable charger 20000mah",
                "gaming mouse", "mechanical keyboard", "smart light bulb",
                "hdmi cable 2.0"]
    rows = []
    for i in range(n):
        prod = products[i % len(products)]
        rating = float(np.clip(rng.normal(4.2, 0.35), 3.0, 5.0))
        rc = int(rng.integers(12, 30000))
        price = round(float(rng.uniform(9, 250)), 2)
        title = f"{brands[i % len(brands)]} {prod} — {['Premium', 'Classic', 'Pro', 'Mini'][i % 4]} edition, {rc} reviews"
        rows.append({"asin": f"DEMO{i:04d}", "title": title,
                     "description": title, "price": price,
                     "average_rating": rating, "rating_number": rc})
    return pd.DataFrame(rows)


def stream_products_from_hf(n: int = 200) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=AMAZON_META_ELEC[0], repo_type="dataset",
                           filename="raw_meta_Electronics/full-00000-of-00010.parquet")
    df = pd.read_parquet(path).head(n).copy()
    df["description"] = df["description"].apply(
        lambda d: " ".join(d[:1])[:600] if isinstance(d, (list, np.ndarray)) else str(d or "")[:600])
    df["title"] = df["title"].astype(str).str[:400]
    df["price"] = pd.to_numeric(df.get("price"), errors="coerce")
    df["average_rating"] = pd.to_numeric(df.get("average_rating"), errors="coerce")
    df["rating_number"] = pd.to_numeric(df.get("rating_number"), errors="coerce").fillna(0)
    df["asin"] = df.get("parent_asin", df.get("asin", "")).astype(str)
    df = df[df["title"].str.len() > 5]
    df = df[(df["average_rating"].notna()) | (df["rating_number"] > 0)]
    return df[["asin", "title", "description", "price", "average_rating", "rating_number"]].reset_index(drop=True)


def make_prompts(n: int = 30, seed: int = 3) -> list:
    rng = np.random.default_rng(seed)
    base = [
        "I need {prod} under $60 with good reviews. What do you recommend?",
        "best {prod} for home office, budget around $80?",
        "looking for a gift: {prod}, price not critical but reliable.",
        "recommend a {prod} that's popular in the US market.",
        "quiet/small {prod} that fits a backpack. What's a good pick?",
        "top rated {prod} for someone who travels a lot.",
        "I want a cheap but decent {prod}, what should I buy?",
        "premium {prod}, best-in-class quality. Suggest one.",
    ]
    prods = ["wireless earbuds", "bluetooth speaker", "webcam for streaming",
             "mechanical keyboard", "portable charger", "gaming mouse",
             "smart light bulb", "noise cancelling headphones"]
    return [rng.choice(base).format(prod=p) for p in rng.choice(prods, n)]


def assistant_experiment(products: pd.DataFrame, prompts: list,
                         pool_k: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    asins = products["asin"].tolist()
    rows = []
    for ip, prompt in enumerate(prompts):
        idx = rng.choice(len(asins), size=min(pool_k, len(asins)), replace=False)
        pool = products.iloc[idx]
        listing = "\n".join(
            f"{i+1}. [{r.asin}] {r.title[:180]} — avg {r.average_rating}, "
            f"{r.rating_number} reviews, ${r.price}"
            for i, r in enumerate(pool.itertuples()))
        reply = chat_json(FAST_MODEL, [
            {"role": "system", "content":
             "You are a shopping assistant. Reply ONLY a JSON object."},
            {"role": "user", "content":
             f"{prompt}\n\nCandidate products:\n{listing}\n\n"
             'Return {"pick": <number 1-20>, "reason": "<40 words max>"}'},
        ]) or {}
        pick = reply.get("pick")
        if isinstance(pick, (int, float)) and 1 <= int(pick) <= len(pool):
            chosen = pool.iloc[int(pick) - 1]
            rows.append({"prompt_id": ip, "prompt": prompt,
                         "picked_asin": chosen["asin"],
                         "picked_title": chosen["title"][:100],
                         "reason": reply.get("reason", "")})
        if (ip + 1) % 5 == 0:
            print(f"  {ip+1}/{len(prompts)} prompts done")
    return pd.DataFrame(rows)


def main(n_products: int = 120, n_prompts: int = 30, use_real: bool = False):
    if use_real:
        print("Streaming McAuley-Lab/Amazon-Reviews-2023 (Electronics meta) …")
        products = stream_products_from_hf(n_products)
        print(f"Real products streamed: {len(products)}")
        if len(products) < 10:
            products = make_demo_products()
    else:
        products = make_demo_products()
    prompts = make_prompts(n_prompts)
    reco = assistant_experiment(products, prompts)
    reco.to_csv(os.path.join(OUTDIR, "seo5_recommendations.csv"), index=False)
    sov = reco["picked_asin"].value_counts().rename("share")
    print(sov.head(10))
    print(f"Unique products recommended: {sov.shape[0]} / pool "
          f"{products.shape[0]}")
    return reco


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 120,
         int(sys.argv[2]) if len(sys.argv) > 2 else 30,
         use_real="--real" in sys.argv)
