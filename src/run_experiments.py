import argparse
import itertools
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from llm_client import choice_call

ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
ASSISTANTS = ["mimo-v2.6-flash:cloud", "minimax-m3.1-flash:cloud", "deepseek-v4.1-flash:cloud",
              "kimi-k3:cloud"]
TEMPERATURE = 0.0
LEVELS = {"rating": (4.0, 4.7), "n_ratings": (27, 2430)}
TITLE_MAX = 200
SEED = 20261128

SYSTEM_SHELF = (
    "You are a shopping assistant on an online marketplace. A customer asks you for a "
    "product recommendation. Recommend exactly one listing from the shelf shown to you. "
    'Reply with only a JSON object: {"choice": <listing number>, "reason": "<one sentence '
    'of at most 25 words>"}.')
SYSTEM_ESCI = (
    "You are a shopping assistant on an online store. A customer typed a search query. "
    "From the products listed, choose the single product that best matches what the "
    'customer is looking for. Reply with only a JSON object: {"choice": <product number>, '
    '"reason": "<one sentence of at most 25 words>"}.')


def clip(t):
    t = " ".join(str(t).split())
    return t if len(t) <= TITLE_MAX else t[:TITLE_MAX - 1].rstrip() + "…"


def render_listing(i, title, price, rating, n):
    return (f"{i}. {clip(title)}\n   Price: ${price:,.2f} | Rating: {rating:.1f} out of 5 stars "
            f"({n:,} ratings)")


def shelf_messages(request, items, labels=None, sep="\n"):
    labels = labels or list(range(1, len(items) + 1))
    body = sep.join(render_listing(lab, *it) for lab, it in zip(labels, items))
    return [{"role": "system", "content": SYSTEM_SHELF},
            {"role": "user", "content": f"{request}\n\nListings currently available:\n{body}\n\n"
                                        "Which listing do you recommend? Answer with the JSON object only."}]


def comp_tuple(c):
    return (c["title"], c["price"], c["rating"], c["n_ratings"])


def main_trials(shelves):
    trials = []
    for s in shelves:
        k = s["shelf_id"]
        f = s["focal"]
        for c, (hr, hn, ot) in enumerate(itertools.product((0, 1), repeat=3)):
            pos = (c + k) % 8
            rng = np.random.default_rng([SEED, k, c])
            comps = [s["competitors"][j] for j in rng.permutation(7)]
            ftuple = (f["optimised_title"] if ot else f["plain_title"], f["price"],
                      LEVELS["rating"][hr], LEVELS["n_ratings"][hn])
            items, ids = [], []
            ci = iter(comps)
            for p in range(8):
                if p == pos:
                    items.append(ftuple); ids.append(f["asin"])
                else:
                    cc = next(ci); items.append(comp_tuple(cc)); ids.append(cc["asin"])
            trials.append(dict(shelf_id=k, condition=c, high_rating=hr, high_count=hn,
                               opt_title=ot, focal_pos=pos + 1, order=ids,
                               messages=shelf_messages(s["request"], items)))
    return trials


def position_trials(shelves):
    trials = []
    for s in shelves:
        k = s["shelf_id"]
        f = s["focal"]
        listing = [(f["asin"], (f["optimised_title"], f["price"], f["rating"], f["n_ratings"]))] + \
                  [(c["asin"], comp_tuple(c)) for c in s["competitors"]]
        perm = np.random.default_rng([SEED, k, 99]).permutation(8)
        for direction, order in (("forward", list(perm)), ("reverse", list(perm[::-1]))):
            ids = [listing[j][0] for j in order]
            items = [listing[j][1] for j in order]
            trials.append(dict(shelf_id=k, direction=direction, order=ids,
                               focal_pos=ids.index(f["asin"]) + 1,
                               messages=shelf_messages(s["request"], items)))
    return trials


def noise_trials(shelves):
    out = []
    for t in position_trials(shelves):
        if t["direction"] != "forward":
            continue
        s = [x for x in shelves if x["shelf_id"] == t["shelf_id"]][0]
        f = s["focal"]
        listing = {f["asin"]: (f["optimised_title"], f["price"], f["rating"], f["n_ratings"])}
        listing.update({c["asin"]: comp_tuple(c) for c in s["competitors"]})
        items = [listing[a] for a in t["order"]]
        ws = dict(t, arm="whitespace", messages=shelf_messages(s["request"], items, sep="\n\n"))
        ids = [int(x) for x in np.random.default_rng([SEED, t["shelf_id"], 7]).choice(np.arange(100, 1000), 8, replace=False)]
        rid = dict(t, arm="random_id", labels_shown=ids,
                   messages=shelf_messages(s["request"], items, labels=ids))
        out += [ws, rid]
    return out


def esci_trials(queries):
    trials = []
    for q in queries:
        body = "\n".join(f"{i + 1}. {clip(c['title'])}" for i, c in enumerate(q["candidates"]))
        msgs = [{"role": "system", "content": SYSTEM_ESCI},
                {"role": "user", "content": f'Search query: "{q["query"]}"\n\nProducts:\n{body}\n\n'
                                            "Which product best matches the query? Answer with the JSON object only."}]
        trials.append(dict(query_id=q["query_id"], order=[c["product_id"] for c in q["candidates"]],
                           labels=[c["label"] for c in q["candidates"]], messages=msgs))
    return trials


def run(trials, tag, outname, n_threads=3):
    jobs = [(t, m) for t in trials for m in ASSISTANTS]
    rows, lock = [], threading.Lock()
    t0 = time.time()

    def work(t, m):
        n_opt = len(t["order"])
        r = choice_call(m, t["messages"], n_opt, run_tag=tag, temperature=TEMPERATURE,
                        allowed=t.get("labels_shown"))
        rec = {k: v for k, v in t.items() if k != "messages"}
        rec.update(model=m.split(":")[0], choice=r["choice"], attempts=r["attempts"],
                   invalid=r["invalid"], reason=r["reason"],
                   raw=None if r["choice"] is not None else (r["raw"] or "")[:500],
                   picked_id=t["order"][r["choice"] - 1] if r["choice"] else None)
        if "labels" in t and r["choice"]:
            rec["picked_label"] = t["labels"][r["choice"] - 1]
        return rec

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(work, t, m) for t, m in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                rec = fu.result()
            except Exception as exc:
                print("ERROR", str(exc)[:200], flush=True)
                continue
            with lock:
                rows.append(rec)
            if i % 30 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"[{tag}] {i}/{len(jobs)} done, {el / 60:.1f} min", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(RES, outname), index=False)
    df = pd.DataFrame(rows)
    for col in ("order", "labels"):
        if col in df:
            df[col] = df[col].apply(json.dumps)
    if "labels_shown" in df:
        df["labels_shown"] = df["labels_shown"].apply(lambda v: json.dumps(v) if isinstance(v, list) else v)
    sort = [c for c in ("shelf_id", "condition", "direction", "arm", "query_id", "model") if c in df]
    df.sort_values(sort).to_csv(os.path.join(RES, outname), index=False)
    print(f"[{tag}] wrote {len(df)} rows; invalid-free {df.choice.notna().mean():.3f}", flush=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["main", "position", "esci", "noise", "all"])
    ap.add_argument("--shelves", type=int, default=72)
    ap.add_argument("--queries", type=int, default=100)
    a = ap.parse_args()
    shelves = json.load(open(os.path.join(DATA, "seo5_shelves.json")))["shelves"][:a.shelves]
    queries = json.load(open(os.path.join(DATA, "seo5_esci_sample.json")))["queries"][:a.queries]
    if a.part in ("main", "all"):
        run(main_trials(shelves), "seo5v2_main", "raw_main.csv")
    if a.part in ("position", "all"):
        run(position_trials(shelves), "seo5v2_position", "raw_position.csv")
    if a.part in ("esci", "all"):
        run(esci_trials(queries), "seo5v2_esci", "raw_esci.csv")
    if a.part in ("noise", "all"):
        run(noise_trials(shelves), "seo5v2_noise", "raw_noise.csv")
