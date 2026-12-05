# Share of Voice in LLM Shopping Assistants: replication package

Code, derived data and results for *Share of Voice in LLM Shopping Assistants: How Ratings, Titles and Position Bias Shape Product Recommendations* (D. Margaris, K. I. Roumeliotis, D. Spiliotopoulos, N. D. Tselikas). Citation metadata are in `CITATION.cff`.

## Contents

```
data/
  seo5_shelves.json          72 category-matched shelves of eight Amazon Reviews 2023 listings
  seo5_esci_sample.json      100 random US queries of the Amazon Shopping Queries (ESCI) dataset with their labelled candidates
results/
  raw_main.csv               lever manipulation (2 x 2 x 2 within shelf, Latin-square focal slot): 2,304 recommendations
  raw_position.csv           order reversal: 576 recommendations
  raw_noise.csv              noise floor (blank lines, random three-digit labels): 576 recommendations
  raw_esci.csv               relevance alignment with human ESCI labels: 400 picks
  raw_main_replication.csv   lever manipulation repeated with gpt-oss-120b (Supplementary Text S4): 576 recommendations
  cache_v2.sqlite3           every assistant reply (table cache) and every request attempt (table calls)
  seo5_v2_stats.json         every statistic reported in the paper
  seo5_v2_main_cells.csv     focal share of voice by assistant and cell
  best_version_zeros.json    shelves on which the focal listing (best version, or any version) was never recommended
  pilot/                     pilot study (Supplementary Text S1): its picks and the statistics derived from them
  review_analyses.json       replication statistics and competitor dominance on the shelves without a focal win
  clogit_bias_simulation.json  Monte Carlo check of the conditional logit (Supplementary Text S5)
src/
  ollama_cloud.py            chat request to the Ollama API
  llm_client.py              reply cache, request log, JSON validation and retries
  build_data.py              builds data/ from the two public datasets
  run_experiments.py         runs the four designs
  analyze.py                 marginal effects, logit models, position and noise-floor tests, relevance tests, Holm adjustment
  best_version_zeros.py      shelves without a focal recommendation
  run_replication.py         repeats the lever manipulation with gpt-oss-120b
  review_analyses.py         analyses of the replication and of competitor dominance
  clogit_bias_simulation.py  Monte Carlo check of the conditional logit
  pilot/                     pilot scripts and their offline re-analysis
```

## Requirements

Python 3.13 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The source datasets are read from the local Hugging Face cache, at the revisions used in the study:

```bash
hf download McAuley-Lab/Amazon-Reviews-2023 raw_meta_Electronics/full-00000-of-00010.parquet \
  --repo-type dataset --revision 2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e
hf download khanmu2003/amazon-shopping-queries-dataset --repo-type dataset \
  --revision 85d816825103e09b98b6bfd7bf06e5b28ccfaac3
hf download sentence-transformers/all-MiniLM-L6-v2
```

## Reproduce

Run from the repository root.

```bash
HF_HUB_OFFLINE=1 python src/build_data.py
python src/run_experiments.py --part all --shelves 72 --queries 100
HF_HUB_OFFLINE=1 python src/analyze.py
python src/best_version_zeros.py
HF_HUB_OFFLINE=1 python src/pilot/posthoc_analysis.py
```

- `build_data.py` rebuilds `data/` byte for byte.
- `run_experiments.py` replays every request from `results/cache_v2.sqlite3`, so it makes no new model calls and rewrites the four `raw_*.csv` files unchanged.
- `analyze.py` and `best_version_zeros.py` recompute `seo5_v2_stats.json`, `seo5_v2_main_cells.csv` and `best_version_zeros.json` from the raw files.
- `posthoc_analysis.py` recomputes the pilot statistics from the files in `results/pilot/`.

## Running the assistants again

Requests that are not in the cache are sent to an Ollama server at `http://localhost:11434`. The assistants are Ollama cloud models: `deepseek-v4.1-flash:cloud`, `kimi-k3:cloud`, `mimo-v2.6-flash:cloud` and `minimax-m3.1-flash:cloud`. They were run at temperature 0 with a 4,096-token context and thinking disabled. To use them, sign in to Ollama on the machine running the server (`ollama signin`). No credentials are stored in this repository.

Cloud model tags can be updated by their providers, so new replies may differ from the cached ones. To start a fresh run, move `results/cache_v2.sqlite3` and the `raw_*.csv` files aside.

## Data sources

- Amazon Reviews 2023 product metadata, McAuley Lab (https://amazon-reviews-2023.github.io/), Electronics file 1 of 10, research use.
- Amazon Shopping Queries dataset (https://github.com/amazon-science/esci-data), Apache-2.0.
