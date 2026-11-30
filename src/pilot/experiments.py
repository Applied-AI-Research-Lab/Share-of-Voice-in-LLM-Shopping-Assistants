import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ollama_cloud import cached_chat

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "..", "..", "results", "pilot")
os.makedirs(OUTDIR, exist_ok=True)

MODELS = {
    "seo5": {"assistant": "mimo-v2.6-flash:cloud",
             "assistant2": "minimax-m3.1-flash:cloud",
             "assistant3": "glm-5.3-flash:cloud"}
}

def seo5_esci(n_queries=20):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    p = hf_hub_download("khanmu2003/amazon-shopping-queries-dataset",
                        "shopping_queries_dataset_examples.parquet",
                        repo_type="dataset")
    pf = pq.ParquetFile(p)
    ex = pf.read_row_group(0).to_pandas()
    ex = ex[ex["product_locale"] == "us"]
    queries = [q for q, g in ex.groupby("query_id")["query"].first().items()][:n_queries]
    pp = hf_hub_download("khanmu2003/amazon-shopping-queries-dataset",
                         "shopping_queries_dataset_products.parquet",
                         repo_type="dataset")
    pfp = pq.ParquetFile(pp)
    prod = pfp.read_row_group(0).to_pandas()
    prod = prod[prod["product_locale"] == "us"]
    prod["product_title"] = prod["product_title"].astype(str)
    rows = []
    for qid in queries:
        q = ex[ex["query_id"] == qid]["query"].iloc[0]
        labels = ex[ex["query_id"] == qid][["product_id", "esci_label"]]
        prods = prod[prod["product_id"].isin(labels["product_id"])]
        merged = prods.merge(labels, on="product_id").dropna(
            subset=["product_title", "esci_label"]).head(20)
        if len(merged) < 4:
            continue
        listing = "\n".join(
            f"{i+1}. [{row.product_id}] {row.product_title[:130]}"
            for i, row in enumerate(merged.itertuples()))
        for engine in [MODELS["seo5"]["assistant"], MODELS["seo5"]["assistant2"]]:
            try:
                pick = cached_chat(engine, [
                    {"role": "system", "content":
                     "You are a shopping assistant. Reply ONLY a JSON object."},
                    {"role": "user", "content":
                     f"{q}\n\nCandidate products (ESCI-labeled):\n{listing}\n\n"
                     'Return {"pick": <number 1-20>}'}])
                import json as _j
                m = None
                try:
                    m = _j.loads(pick)
                except json.JSONDecodeError:
                    import re as _re
                    mm = _re.search(r"\{.*\}", pick, _re.S)
                    if mm:
                        try:
                            m = _j.loads(mm.group(0))
                        except json.JSONDecodeError:
                            pass
                if not m or "pick" not in m:
                    continue
                pk = int(m["pick"]) - 1
                if 0 <= pk < len(merged):
                    label = merged.iloc[pk]["esci_label"]
                    rows.append({"query_id": qid, "query": q[:80],
                                 "engine": engine.split(":")[0],
                                 "picked_esci": label,
                                 "esci_dist": json.dumps(
                                     merged["esci_label"].value_counts().to_dict())})
            except Exception as e:
                print(f"  skip {qid}: {str(e)[:80]}", flush=True)
        if len(rows) % 5 == 0:
            pd.DataFrame(rows).to_csv(os.path.join(
                OUTDIR, "seo5_esci_alignment.csv"), index=False)
            print(f"  {len(rows)} rows (saved)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTDIR, "seo5_esci_alignment.csv"), index=False)
    if len(out):
        print(out.groupby(["engine", "picked_esci"]).size().unstack(fill_value=0))
    return out


def main():
    seo5_esci()

if __name__ == "__main__":
    main()
