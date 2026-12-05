import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_experiments as rx

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shelves", type=int, default=72)
    a = ap.parse_args()
    rx.ASSISTANTS = ["gpt-oss:120b-cloud"]
    shelves = json.load(open(os.path.join(rx.DATA, "seo5_shelves.json")))["shelves"][:a.shelves]
    rx.run(rx.main_trials(shelves), "seo5v2_main_replication", "raw_main_replication.csv", n_threads=3)
