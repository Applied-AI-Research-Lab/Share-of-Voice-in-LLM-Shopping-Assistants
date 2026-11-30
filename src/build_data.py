import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
os.makedirs(DATA, exist_ok=True)
HF = os.path.expanduser("~/.cache/huggingface/hub")
AMZ = os.path.join(HF, "datasets--McAuley-Lab--Amazon-Reviews-2023/snapshots/"
                   "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/raw_meta_Electronics/"
                   "full-00000-of-00010.parquet")
ESCI_DIR = os.path.join(HF, "datasets--khanmu2003--amazon-shopping-queries-dataset/"
                        "snapshots/85d816825103e09b98b6bfd7bf06e5b28ccfaac3")
SEED = 20261128
SHELF_SIZE = 8

CATEGORIES = {
    "Headphones & Earbuds > Earbud Headphones": "pair of earbud headphones",
    "Bags, Cases & Sleeves > Backpacks": "laptop backpack",
    "Laptops > Traditional Laptops": "laptop",
    "Bags, Cases & Sleeves > Sleeves": "laptop sleeve",
    "Cables > HDMI Cables": "HDMI cable",
    "Portable Speakers & Docks > Portable Bluetooth Speakers": "portable Bluetooth speaker",
    "Data Storage > USB Flash Drives": "USB flash drive",
    "Keyboards, Mice & Accessories > Keyboards": "computer keyboard",
    "Headphones & Earbuds > Over-Ear Headphones": "pair of over-ear headphones",
    "Cables & Interconnects > Lightning Cables": "Lightning charging cable",
    "Bags, Cases & Sleeves > Messenger & Shoulder Bags": "laptop messenger bag",
    "Keyboards, Mice & Accessories > Mice": "computer mouse",
    "Wearable Technology > Smartwatches": "smartwatch",
    "Power Strips & Surge Protectors > Power Strips": "power strip",
    "Cables > Stereo Jack Cables": "3.5mm audio cable",
    "Cord Management > Cable Ties": "pack of cable ties",
    "Computers & Accessories > Monitors": "computer monitor",
    "Ethernet Cables > Cat 6 Cables": "Cat 6 Ethernet cable",
    "Computers & Tablets > Tablets": "tablet",
    "Fans & Cooling > Case Fans": "PC case fan",
    "Speakers > Coaxial Speakers": "set of coaxial car speakers",
    "Tablet Accessories > Stands": "tablet stand",
    "Power Accessories > Power Converters": "travel voltage converter",
    "TV Mounts, Stands & Turntables > TV Wall & Ceiling Mounts": "TV wall mount",
    "Laptop Accessories > Stands": "laptop stand",
    "Ethernet Cables > Cat 7 Cables": "Cat 7 Ethernet cable",
    "Cord Management > Cable Straps": "set of reusable cable straps",
    "Computer Components > Single Board Computers": "single-board computer",
    "Internal Components > Graphics Cards": "graphics card",
    "Monitor Accessories > Monitor Stands": "monitor stand",
    "Headphones & Earbuds > On-Ear Headphones": "pair of on-ear headphones",
    "Binoculars & Scopes > Binoculars": "pair of binoculars",
    "Keyboards, Mice & Accessories > Keyboard & Mouse Combos": "keyboard and mouse combo",
    "Internal Components > Internal Power Supplies": "PC power supply",
    "Desktops > Towers": "desktop computer",
    "Memory Cards > Micro SD Cards": "microSD card",
    "Internal Components > Motherboards": "motherboard",
    "Computer Cable Adapters > DVI-HDMI Adapters": "DVI-to-HDMI adapter",
    "Laptop Accessories > Docking Stations": "laptop docking station",
    "Surveillance Cameras > Bullet Cameras": "outdoor security camera",
    "Car Safety & Security > Vehicle Backup Cameras": "backup camera for my car",
    "Tripods & Monopods > Complete Tripods": "camera tripod",
    "Digital Cameras > Point & Shoot Digital Cameras": "point-and-shoot digital camera",
    "Cables > Coaxial Cables": "coaxial cable",
    "Surveillance Cameras > Dome Cameras": "dome security camera",
    "Computer Accessories & Peripherals > USB Hubs": "USB hub",
    "Data Storage > Internal Solid State Drives": "internal SSD",
    "Desktops > Minis": "mini PC",
    "Data Storage > External Hard Drives": "external hard drive",
    "Networking Products > Routers": "Wi-Fi router",
    "CB & Two-Way Radios > Two-Way Radios": "set of two-way radios",
    "Mounts > Speaker Mounts": "pair of speaker wall mounts",
    "Turntables & Accessories > Turntables": "record player",
    "Webcams & VoIP Equipment > Webcams": "webcam",
    "Memory Card Accessories > Memory Card Readers": "memory card reader",
    "Film Cameras > Instant Cameras": "instant camera",
    "Projector Accessories > Projection Screens": "projector screen",
    "USB Gadgets > USB Fans": "USB desk fan",
    "Hard Drive Accessories > Hard Drive Bags & Cases": "hard drive carrying case",
    "Network Adapters > USB Network Adapters": "USB Wi-Fi adapter",
    "Hard Drive Accessories > Enclosures": "hard drive enclosure",
    "Networking Products > Switches": "network switch",
    "Car Video > On-Dash Cameras": "dash cam",
    "Cables & Interconnects > SATA Cables": "SATA cable",
    "External Components > Computer Cases": "PC case",
    "Cord Management > Cable Sleeves": "cable management sleeve",
    "Power Strips & Surge Protectors > Surge Protectors": "surge protector",
    "Sports & Handheld GPS > Running GPS Units": "GPS running watch",
    "Input Devices > Graphics Tablets": "drawing tablet",
    "Bags, Cases & Sleeves > Briefcases": "laptop briefcase",
    "Car Audio > Car Stereo Receivers": "car stereo receiver",
    "Fans & Cooling > CPU Cooling Fans": "CPU cooler",
    "Professional Video Accessories > Stabilizers": "camera stabilizer",
    "Cord Management > Cable Raceways": "cable raceway kit",
    "Surveillance Video Equipment > Surveillance DVR Kits": "security camera system",
    "Antennas > TV Antennas": "TV antenna",
    "Ethernet Cables > Cat 5e Cables": "Cat 5e Ethernet cable",
    "Receivers & Amplifiers > Amplifiers": "audio amplifier",
    "Monitor Accessories > Monitor Arms": "monitor arm",
    "Speakers > Sound Bars": "soundbar",
    "Audio & Video Accessories > Computer Headsets": "computer headset",
    "Storage & Presentation Materials > Digital Picture Frames": "digital picture frame",
    "Accessories & Supplies > Cable Organizer Bags & Cases": "cable organizer bag",
    "Portable Audio & Video > Digital Voice Recorders": "digital voice recorder",
    "Cord Management > Floor Cord Covers": "floor cord cover",
    "Lighting > On-Camera Video Lights": "on-camera LED video light",
    "GPS, Finders & Accessories > Item Finders": "item tracker",
    "External Components > KVM Switches": "KVM switch",
    "Audio & Video Accessories > Computer Speakers": "set of computer speakers",
    "Cleaning & Repair > Compressed Air Dusters": "compressed air duster",
    "Video > Sports & Action Video Cameras": "action camera",
    "Networking Products > Whole Home & Mesh Wi-Fi Systems": "mesh Wi-Fi system",
    "Data Storage > External Solid State Drives": "external SSD",
    "Cables & Interconnects > USB Cables": "USB cable",
}

REQUESTS = [
    "I'm shopping for {a_noun}. Which one of these would you recommend I buy?",
    "I need {a_noun} and want good value for my money. Which of these should I get?",
    "I want {a_reliable} {noun} that will last. Which one would you pick for me?",
    "This is my first time buying {a_noun}. Which of these listings is the best choice?",
]


def with_article(phrase):
    w = phrase.split()[0]
    an = (w[0].lower() in "aeio") or w.upper() in ("HDMI", "SSD") or \
        (w[0].lower() == "u" and not w.upper().startswith("USB"))
    return ("an " if an else "a ") + phrase


def make_request(k, noun):
    t = REQUESTS[k % len(REQUESTS)]
    return t.format(a_noun=with_article(noun), noun=noun, a_reliable="a reliable")


def first_clause(t):
    return re.split(r"\s*[,|(\[]\s*|\s+[-–—]\s+", t)[0].strip()


def build_shelves():
    df = pd.read_parquet(AMZ, columns=["title", "average_rating", "rating_number", "price",
                                       "store", "categories", "parent_asin"])
    n_total = len(df)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[df.categories.apply(len) >= 3].copy()
    df["pair"] = df.categories.apply(lambda c: f"{c[-2]} > {c[-1]}")
    df["path"] = df.categories.apply(lambda c: " > ".join(c))
    df["title"] = df.title.astype(str).str.strip()
    df["store"] = df.store.fillna("").astype(str).str.strip()
    elig = df[df.price.notna() & (df.price > 0) & df.rating_number.between(20, 10000)
              & df.average_rating.between(3.8, 4.8) & (df.title.str.len() >= 20)
              & (df.store.str.len() > 0)].copy()
    elig["fc"] = elig.title.apply(first_clause)
    elig["focal_ok"] = ((elig.title.str.len() >= 110) & elig.fc.str.len().between(15, 60)
                        & (elig.fc.str.split().str.len() >= 3))
    rng = np.random.default_rng(SEED)
    pairs = list(CATEGORIES)
    order = rng.permutation(len(pairs))
    shelves, skipped = [], []
    for oi in order:
        pair = pairs[oi]
        sub = elig[elig.pair == pair]
        if sub.empty:
            skipped.append((pair, "no listings"))
            continue
        path = sub.path.value_counts().index[0]
        sub = sub[sub.path == path].drop_duplicates("store").drop_duplicates("title")
        foc = sub[sub.focal_ok]
        if len(sub) < SHELF_SIZE or foc.empty:
            skipped.append((pair, f"n={len(sub)} focal={len(foc)}"))
            continue
        f = foc.iloc[int(rng.integers(len(foc)))]
        rest = sub[sub.parent_asin != f.parent_asin]
        comp = rest.iloc[rng.choice(len(rest), SHELF_SIZE - 1, replace=False)]
        k = len(shelves)
        def rec(r):
            return {"asin": r.parent_asin, "store": r.store, "title": r.title,
                    "price": round(float(r.price), 2), "rating": float(r.average_rating),
                    "n_ratings": int(r.rating_number)}
        shelves.append({
            "shelf_id": k, "category_path": path, "noun": CATEGORIES[pair],
            "request_template": k % len(REQUESTS),
            "request": make_request(k, CATEGORIES[pair]),
            "focal": {**rec(f), "plain_title": f.fc, "optimised_title": f.title},
            "competitors": [rec(r) for r in comp.itertuples()],
        })
    meta = {"source_rows": n_total, "eligible_rows": int(len(elig)),
            "categories_curated": len(CATEGORIES), "shelves": len(shelves),
            "skipped": skipped, "seed": SEED}
    return shelves, meta


def build_esci(n_queries=100, max_cands=10):
    import pyarrow.parquet as pq
    ex = pd.read_parquet(os.path.join(ESCI_DIR, "shopping_queries_dataset_examples.parquet"))
    ex = ex[ex.product_locale == "us"]
    rng = np.random.default_rng(SEED + 1)
    qids = ex.query_id.unique()
    perm = rng.permutation(qids)
    chosen, pairs = [], []
    by_q = dict(tuple(ex.groupby("query_id")))
    for q in perm:
        g = by_q[q]
        g = g.iloc[rng.permutation(len(g))].head(max_cands)
        labs = g.esci_label.tolist()
        if len(g) < 4 or "E" not in labs or all(l == "E" for l in labs):
            continue
        chosen.append(q)
        pairs.append(g)
        if len(chosen) == n_queries:
            break
    sel = pd.concat(pairs)
    pf = pq.ParquetFile(os.path.join(ESCI_DIR, "shopping_queries_dataset_products.parquet"))
    need = set(sel.product_id)
    titles = {}
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["product_id", "product_locale", "product_title",
                                          "product_brand"]).to_pandas()
        t = t[(t.product_locale == "us") & t.product_id.isin(need)]
        for r in t.itertuples():
            titles[r.product_id] = (str(r.product_title), str(r.product_brand or ""))
    out = []
    for g in pairs:
        cands = [{"product_id": r.product_id, "label": r.esci_label,
                  "title": titles.get(r.product_id, ("", ""))[0]}
                 for r in g.itertuples()]
        cands = [c for c in cands if c["title"] and c["title"] != "None"]
        if len(cands) < 4 or not any(c["label"] == "E" for c in cands) \
                or all(c["label"] == "E" for c in cands):
            continue
        out.append({"query_id": int(g.query_id.iloc[0]), "query": g["query"].iloc[0],
                    "small_version": int(g.small_version.iloc[0]),
                    "split": g["split"].iloc[0], "candidates": cands})
    meta = {"us_queries_total": int(len(qids)), "sampled": len(out), "seed": SEED + 1,
            "max_candidates": max_cands}
    return out, meta


if __name__ == "__main__":
    shelves, m1 = build_shelves()
    print(json.dumps({k: v for k, v in m1.items() if k != "skipped"}), "skipped:", m1["skipped"])
    esci, m2 = build_esci()
    print(json.dumps(m2))
    with open(os.path.join(DATA, "seo5_shelves.json"), "w") as f:
        json.dump({"meta": m1, "shelves": shelves}, f, indent=1, ensure_ascii=False)
    with open(os.path.join(DATA, "seo5_esci_sample.json"), "w") as f:
        json.dump({"meta": m2, "queries": esci}, f, indent=1, ensure_ascii=False)
