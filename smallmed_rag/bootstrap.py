"""
One-call data bootstrap so the notebooks reproduce the study from a clean checkout.

Prerequisites (as stated in the README): a CUDA GPU, time, and Hugging Face access
(a token in ~/.hf_token, with the Llama-3.x and Gemma-2 licenses accepted for the
reader models used later in notebooks 03-06).

What this downloads/builds (idempotent — each step is skipped if already present):
  * MIRAGE benchmark.json      -> data/mirage/benchmark.json            (~4 MB)
  * MedRAG Textbooks chunks    -> data/corpus/textbooks/chunk/*.jsonl   (HF dataset)
  * StatPearls source + chunks -> data/corpus/statpearls/...            (~1.9 GB tar)
  * MedCPT FAISS index         -> data/corpus/index/                    (GPU, time)

Notebook 00 calls `ensure_mirage()`; notebook 01 calls `ensure_index()`.
"""
from __future__ import annotations
import os, sys, tarfile, urllib.request
from pathlib import Path

from . import config, retrieval
from .statpearls_chunk import build_statpearls_chunks

MIRAGE_URL = "https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json"
STATPEARLS_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
TEXTBOOKS_REPO = "MedRAG/textbooks"        # HF dataset (chunk/*.jsonl)

BENCHMARK_JSON = config.MIRAGE_DIR / "benchmark.json"
STATPEARLS_DIR = config.CORPUS_DIR / "statpearls"
STATPEARLS_TAR = STATPEARLS_DIR / "statpearls_NBK430685.tar.gz"


def _download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}\n    -> {dest}")
    def _hook(b, bs, total):
        if total > 0 and b % 512 == 0:
            pct = min(100, 100 * b * bs / total)
            sys.stdout.write(f"\r    {pct:5.1f}%"); sys.stdout.flush()
    urllib.request.urlretrieve(url, tmp, _hook)
    sys.stdout.write("\r    100.0%\n")
    tmp.rename(dest)


# --------------------------------------------------------------------------- #
def ensure_mirage(force: bool = False) -> Path:
    """Download the MIRAGE benchmark.json if missing. Returns its path."""
    if BENCHMARK_JSON.exists() and not force:
        print(f"MIRAGE benchmark.json present: {BENCHMARK_JSON}")
        return BENCHMARK_JSON
    _download(MIRAGE_URL, BENCHMARK_JSON)
    import json
    n = sum(len(v) for v in json.load(open(BENCHMARK_JSON)).values())
    print(f"MIRAGE ready: {n} questions -> {BENCHMARK_JSON}")
    return BENCHMARK_JSON


def ensure_textbooks() -> int:
    """Download MedRAG Textbooks chunk files into data/corpus/textbooks/chunk/."""
    from huggingface_hub import snapshot_download
    dst = config.CORPUS_DIR / "textbooks"
    chunk_dir = retrieval.TEXTBOOKS_CHUNK
    have = len(list(chunk_dir.glob("*.jsonl"))) if chunk_dir.exists() else 0
    if have:
        print(f"Textbooks chunks present: {have} files")
        return have
    print("Downloading MedRAG/textbooks chunks (HF dataset)...")
    snapshot_download(repo_id=TEXTBOOKS_REPO, repo_type="dataset",
                      local_dir=str(dst), allow_patterns=["chunk/*.jsonl"],
                      token=config.hf_token())
    n = len(list(chunk_dir.glob("*.jsonl")))
    print(f"Textbooks ready: {n} chunk files -> {chunk_dir}")
    return n


def ensure_statpearls() -> int:
    """Download + extract + chunk StatPearls into data/corpus/statpearls/chunk/."""
    chunk_dir = retrieval.STATPEARLS_CHUNK
    have = len(list(chunk_dir.glob("*.jsonl"))) if chunk_dir.exists() else 0
    if have:
        print(f"StatPearls chunks present: {have} files")
        return have
    if not retrieval.STATPEARLS_SRC.exists():
        if not STATPEARLS_TAR.exists():
            _download(STATPEARLS_URL, STATPEARLS_TAR)
        print("  extracting StatPearls tarball (this takes a few minutes)...")
        with tarfile.open(STATPEARLS_TAR) as t:
            t.extractall(STATPEARLS_DIR)
    print("  chunking StatPearls .nxml with the vendored MedRAG chunker...")
    n = build_statpearls_chunks(str(retrieval.STATPEARLS_SRC), str(chunk_dir))
    print(f"StatPearls ready: {n} chunks -> {chunk_dir}")
    return n


def ensure_corpus():
    """Textbooks + StatPearls chunk files present (no embedding yet)."""
    ensure_textbooks()
    ensure_statpearls()


def ensure_index(force: bool = False) -> dict:
    """Full retrieval bootstrap: corpora -> MedCPT embeddings -> flat FAISS index.

    Heavy step: embeds ~0.49M chunks with MedCPT-Article-Encoder on the GPU.
    Idempotent: returns the cached meta if the index already exists.
    """
    if retrieval.FAISS_INDEX.exists() and retrieval.META_JSON.exists() and not force:
        import json
        print(f"FAISS index present: {retrieval.FAISS_INDEX}")
        return json.load(open(retrieval.META_JSON))
    ensure_corpus()
    print("Building MedCPT FAISS index (GPU embedding of the full corpus)...")
    meta = retrieval.build_index(force=force)
    print(f"Index ready: {meta['n_chunks']} chunks, dim {meta['dim']} -> {retrieval.INDEX_DIR}")
    return meta
