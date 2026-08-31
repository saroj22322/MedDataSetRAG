# Does Retrieval Actually Help Small Medical LLMs?

A Cross-Family and Position-Sensitivity Study below 8B.
Paper + repo: https://github.com/saroj22322/MedDataSetRAG

## Contents
- `00_data.ipynb` — build the frozen 1,500-question MIRAGE subsample.
- `01_retrieval.ipynb` — build the MedCPT index over Textbooks + StatPearls, cache top-k.
- `03_rq1_scaling.ipynb` — RQ1: RAG vs CoT across three families and sizes.
- `04_rq2_ksweep.ipynb` — RQ2: useful retrieval depth k.
- `05_rq3_position_noise.ipynb` — RQ3: position (lost-in-the-middle) and distractor noise.
- `06_synthesis.ipynb` — final tables and figures.
- `07_rq3_verified_gold.ipynb` — verified-gold RQ3 on BioASQ (paper Section 4.6): inject each
  question's source PubMed abstract as a guaranteed gold passage among distractors.
- `smallmed_rag/` — the shared implementation the notebooks call (see below).
- `results/` — the summary outputs (per-RQ CSV/JSON + manifests).
- `figures/` — generated figures.
- `notebook_executed/` — the notebooks **as executed**, with outputs/tables/figures inline
  (read the results without running; numbers match the paper). The top-level notebooks are
  the clean, portable copies you run to reproduce.
- `requirements.txt` — pinned dependencies.

## What is `smallmed_rag/`?
It is the project's Python package — the actual implementation that every notebook
imports (`import smallmed_rag`). The notebooks are thin drivers; the real logic lives
here so the exact same code runs across all experiments (one source of truth, no
copy-paste between notebooks). Modules:
`config` (the frozen grid, seed, model list), `data` (MIRAGE loading + subsample),
`retrieval` (MedCPT + FAISS), `reader` (batched greedy generation), `prompts` (MedRAG
CoT/RAG templates + answer parser), `evaluation` (accuracy + bootstrap CIs),
`runner` (composes them), `reproducibility` (seeding + provenance), `bootstrap` (downloads
MIRAGE + corpora and builds the index), `rq3_gold` (the verified-gold BioASQ experiment).
**The notebooks do not run without it.**

## Prerequisites
- **One CUDA GPU** (built on a single RTX 4090, 24 GB).
- **Time** — the first run downloads ~2 GB of corpora and embeds ~0.49 M chunks to
  build the retrieval index, then runs nine reader models; budget several hours.
- **Hugging Face access** — put a token in `~/.hf_token`, and accept the licenses for
  the gated reader models (`meta-llama/Llama-3.x`, `google/gemma-2`) on the model hub.
  MIRAGE and the MedRAG corpora are public and download without a token.

## How to run
```bash
pip install -r requirements.txt          # torch 2.5.1+cu124, transformers 4.48, faiss, ...
echo "hf_xxx" > ~/.hf_token              # your HF token (for the gated reader weights)
jupyter lab                              # then run the notebooks IN ORDER:
#   00_data.ipynb        -> downloads MIRAGE, freezes the 1,500-question subsample
#   01_retrieval.ipynb   -> downloads Textbooks+StatPearls, builds the MedCPT FAISS index (heavy)
#   03_rq1_scaling.ipynb -> RQ1   (reader weights auto-download on first use)
#   04_rq2_ksweep.ipynb  -> RQ2
#   05_rq3_position_noise.ipynb -> RQ3
#   06_synthesis.ipynb   -> final tables + figures
#   07_rq3_verified_gold.ipynb -> verified-gold RQ3 on BioASQ (Section 4.6)
```
Just run the cells top to bottom. **Notebook `00` auto-downloads MIRAGE and notebook
`01` auto-downloads the corpora and builds the index** (`smallmed_rag.bootstrap`), so
no manual data setup is needed; every step is idempotent and skips work already done.
The notebooks are path-portable — they work wherever the repo is cloned. Everything is
deterministic (single global seed, greedy decoding); each results file carries a
provenance stamp. All large, regenerable data (corpus, index, model weights) is written
under `data/` and is git-ignored.
