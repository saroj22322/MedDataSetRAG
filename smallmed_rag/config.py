"""
Central, versioned configuration for the study:

    "Does Retrieval Actually Help Small Medical LLMs?
     A Cross-Family and Position-Sensitivity Study below 8B"

Everything that defines an experiment lives here so that a single import fixes
the grid, the seeds, the paths, and the model list. Changing an experiment means
editing this file, which is tracked, rather than editing a notebook cell.

Scientific-reproducibility rules enforced here:
  * One global SEED, applied to python/numpy/torch and to every subsample.
  * Model list, k-grid, positions, and subsample size are constants decided
    BEFORE looking at any result (pre-registration of the grid).
  * All paths are absolute and derived from this file's location.
"""
from __future__ import annotations
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent          # ~/notebooks/FinalProjectInitial
DATA_DIR     = PROJECT_ROOT / "data"
MIRAGE_DIR   = DATA_DIR / "mirage"
CORPUS_DIR   = DATA_DIR / "corpus"
RESULTS_DIR  = PROJECT_ROOT / "results"
FIGURES_DIR  = PROJECT_ROOT / "figures"
LOGS_DIR     = PROJECT_ROOT / "logs"
# HF model/dataset cache kept on the big root volume, not $HOME.
HF_CACHE_DIR = PROJECT_ROOT / "data" / "hf_cache"

for _d in (DATA_DIR, MIRAGE_DIR, CORPUS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR, HF_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Route HuggingFace caches here (must be set before importing transformers/datasets).
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
# Fast parallel model downloads (hf_transfer). 7 models (~48 GB) otherwise bottleneck.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Reduce CUDA fragmentation OOMs under variable-length batched generation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --------------------------------------------------------------------------- #
# Reproducibility                                                             #
# --------------------------------------------------------------------------- #
SEED = 20260719  # single global seed, used everywhere (also the submission date)

# --------------------------------------------------------------------------- #
# MIRAGE datasets (Xiong et al. 2024)                                          #
# --------------------------------------------------------------------------- #
# The five component datasets and whether each is multiple-choice (letter) or
# yes/no/maybe. n_options is used for the random-chance floor.
MIRAGE_DATASETS = {
    "mmlu":     {"n_options": 4, "type": "mc"},   # MMLU-Med
    "medqa":    {"n_options": 4, "type": "mc"},   # MedQA-US (4-option)
    "medmcqa":  {"n_options": 4, "type": "mc"},   # MedMCQA
    "pubmedqa": {"n_options": 3, "type": "yn"},   # yes/no/maybe
    "bioasq":   {"n_options": 2, "type": "yn"},   # yes/no
}

# --------------------------------------------------------------------------- #
# Sub-sampling protocol (pre-registered)                                       #
# --------------------------------------------------------------------------- #
# Stratified subsample balanced across the five datasets, fixed before any run.
SUBSAMPLE_TOTAL     = 1500          # ~1500 questions, target of the plan
SUBSAMPLE_BALANCED  = True          # equal per-dataset target where available

# --------------------------------------------------------------------------- #
# Retrieval                                                                    #
# --------------------------------------------------------------------------- #
RETRIEVER = "medcpt"                # MedCPT (ncbi) — the plan's retriever
MEDCPT_QUERY_ENCODER   = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE_ENCODER = "ncbi/MedCPT-Article-Encoder"
CORPORA = ["textbooks", "statpearls"]     # HF: MedRAG/textbooks, MedRAG/statpearls
MEDCPT_MAX_LEN = 512                 # MedCPT context length
DEFAULT_K = 5                        # fixed k for RQ1 (MedRAG default snippet count)

# --------------------------------------------------------------------------- #
# Models (pre-registered ladder)                                              #
# --------------------------------------------------------------------------- #
# family -> list of (label, hf_id, approx_params_B, gated)
MODELS = {
    "qwen2.5": [
        ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 0.5, False),
        ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 1.5, False),
        ("Qwen2.5-3B",   "Qwen/Qwen2.5-3B-Instruct",   3.0, False),
        ("Qwen2.5-7B",   "Qwen/Qwen2.5-7B-Instruct",   7.0, False),
    ],
    "llama3": [
        ("Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct", 1.0, True),
        ("Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct", 3.0, True),
        ("Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", 8.0, True),
    ],
    # Third family (Gemma-2, text-only, natively supported by transformers 4.48).
    # Gemma-3 needs transformers >=4.50, not adopted mid-study for reproducibility.
    # gemma-2-9b (~9.2B) is just above the "below 8B" line — kept as a boundary point.
    "gemma2": [
        ("Gemma2-2B", "google/gemma-2-2b-it", 2.6, True),
        ("Gemma2-9B", "google/gemma-2-9b-it", 9.0, True),
    ],
    # NOTE: Phi-3.x was evaluated as a candidate family but EXCLUDED — see reader.py:
    # transformers 4.48 (pinned) has a Phi3 LongRoPE device bug (native) and no SDPA in
    # the remote-code path, so long RAG contexts OOM on 24 GB. Upgrading transformers
    # would invalidate the other families' results. Documented as a scope decision.
}

# Cross-family arms for RQ1 (Qwen2.5 is the reference within-family ladder).
SECOND_FAMILIES = ["llama3", "gemma2"]

# --------------------------------------------------------------------------- #
# Experiment grids (pre-registered)                                           #
# --------------------------------------------------------------------------- #
CONDITIONS = ["direct", "cot", "rag"]      # generated by us for every model
RQ2_K_GRID = [0, 1, 2, 4, 8, 16, 32]        # k-sweep
RQ3_POSITIONS = ["first", "middle", "last"] # gold-snippet position among distractors
RQ3_N_DISTRACTORS = [1, 2, 4, 8, 16]        # noise level (gold + N distractors)

# --------------------------------------------------------------------------- #
# Generation                                                                  #
# --------------------------------------------------------------------------- #
# Deterministic decoding for reproducibility: greedy, no sampling.
GEN_MAX_NEW_TOKENS = 512
GEN_DO_SAMPLE      = False
GEN_TEMPERATURE    = 0.0
GEN_DTYPE          = "bfloat16"

# Batched-generation memory control. Prompts are length-sorted and packed into
# batches under a token budget (so long RAG/high-k prompts get small batches and
# short prompts get large ones) — avoids OOM AND wasted padding. A hard per-prompt
# input cap (left-truncation preserves the trailing question+options) bounds the
# worst case. Budget scales down for larger readers.
MAX_INPUT_TOKENS = 8192
MAX_BATCH_TOKENS = {  # ~tokens per batch (batch*seqlen) by model size (B)
    2.0: 32000,   # <=2B
    4.0: 16000,   # <=4B  (Phi-3.5 OOM'd at 28k -> lowered)
    8.0: 9000,    # <=8B (7-8B): weights ~15 GB, keep activations bounded
    99.0: 6000,   # >8B (Gemma2-9B ~18.5 GB weights): tightest budget
}

# Floor check: a model must beat random chance on the no-retrieval (direct)
# baseline by at least this absolute margin to enter the ladder (RQ1).
FLOOR_MARGIN = 0.05

# Bootstrap
N_BOOTSTRAP = 10000
BOOTSTRAP_CI = 0.95


def hf_token() -> str | None:
    """Read an HF token from env or ~/.hf_token (kept out of notebooks/results)."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    p = Path.home() / ".hf_token"
    if p.exists():
        return p.read_text().strip()
    return None
