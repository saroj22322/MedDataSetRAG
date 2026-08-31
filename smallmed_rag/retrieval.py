"""
MedCPT retrieval over the MedRAG Textbooks + StatPearls corpora.

Faithful to MedRAG (Xiong et al. 2024):
  * MedCPT loaded as a CLS-pooled sentence-transformer (Transformer + CLS Pooling).
  * Articles embedded as [title, content] PAIRS (MedCPT's two-segment format).
  * Queries embedded as single strings.
  * Flat, exact inner-product FAISS index (IndexFlatIP), no normalisation ->
    deterministic exact search (no ANN randomness).

The corpus chunk records keep MedRAG's fields {id, title, content, contents};
`contents` (= "title. content") is the text shown to the reader LLM, matching MedRAG.

Artifacts (cached under data/corpus/index/):
  corpus.jsonl        all chunks in FAISS-add order (one json per line)
  medcpt.index        faiss IndexFlatIP
  meta.json           counts + provenance
"""
from __future__ import annotations
import os, json
from pathlib import Path

import numpy as np

from . import config

INDEX_DIR   = config.CORPUS_DIR / "index"
CORPUS_JSONL = INDEX_DIR / "corpus.jsonl"
FAISS_INDEX  = INDEX_DIR / "medcpt.index"
EMB_MEMMAP   = INDEX_DIR / "medcpt_embeddings.float32.npy"
META_JSON    = INDEX_DIR / "meta.json"

TEXTBOOKS_CHUNK = config.CORPUS_DIR / "textbooks" / "chunk"
STATPEARLS_SRC  = config.CORPUS_DIR / "statpearls" / "statpearls_NBK430685"
STATPEARLS_CHUNK = config.CORPUS_DIR / "statpearls" / "chunk"


# --------------------------------------------------------------------------- #
# Corpus assembly                                                             #
# --------------------------------------------------------------------------- #
def iter_chunk_files():
    """Yield (source_corpus, jsonl_path) for every chunk file, sorted & stable."""
    for src, d in [("textbooks", TEXTBOOKS_CHUNK), ("statpearls", STATPEARLS_CHUNK)]:
        if not Path(d).exists():
            continue
        for fp in sorted(Path(d).glob("*.jsonl")):
            yield src, fp


def load_all_chunks() -> list[dict]:
    """Load every chunk record with a stable global order and a source tag."""
    records = []
    for src, fp in iter_chunk_files():
        with open(fp) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r["source"] = src
                records.append(r)
    return records


# --------------------------------------------------------------------------- #
# MedCPT encoder (CLS-pooled, faithful to MedRAG's CustomizeSentenceTransformer) #
# --------------------------------------------------------------------------- #
class MedCPTEncoder:
    """MedCPT query/article encoder with CLS pooling, matching MedRAG."""

    def __init__(self, model_name: str, device: str = "cuda", max_len: int = config.MEDCPT_MAX_LEN):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.device = device
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    def encode(self, texts, batch_size: int = 64, show_progress: bool = False):
        """
        texts: list of strings (queries) OR list of [title, content] pairs (articles).
        Returns float32 array [n, dim] of CLS embeddings (no normalisation).
        """
        torch = self.torch
        is_pair = len(texts) > 0 and isinstance(texts[0], (list, tuple))
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        rng = range(0, len(texts), batch_size)
        if show_progress:
            import tqdm; rng = tqdm.tqdm(rng)
        with torch.no_grad():
            for i in rng:
                batch = texts[i:i + batch_size]
                if is_pair:
                    a = [b[0] for b in batch]; b_ = [b[1] for b in batch]
                    enc = self.tok(a, b_, truncation=True, padding=True,
                                   max_length=self.max_len, return_tensors="pt")
                else:
                    enc = self.tok(list(batch), truncation=True, padding=True,
                                   max_length=self.max_len, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                cls = self.model(**enc).last_hidden_state[:, 0, :]  # CLS pooling
                out[i:i + len(batch)] = cls.float().cpu().numpy()
        return out


# --------------------------------------------------------------------------- #
# Index build                                                                 #
# --------------------------------------------------------------------------- #
def build_index(batch_size: int = 128, force: bool = False) -> dict:
    """Embed the whole corpus with MedCPT-Article-Encoder and build a flat IP index."""
    import faiss, torch
    from .reproducibility import provenance, save_json
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    if FAISS_INDEX.exists() and CORPUS_JSONL.exists() and not force:
        return json.load(open(META_JSON))

    records = load_all_chunks()
    n = len(records)
    if n == 0:
        raise RuntimeError("No chunks found — download/chunk the corpora first.")

    # Persist corpus in exact FAISS-add order (line i <-> vector i).
    with open(CORPUS_JSONL, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    enc = MedCPTEncoder(config.MEDCPT_ARTICLE_ENCODER)
    dim = enc.dim
    emb = np.lib.format.open_memmap(EMB_MEMMAP, mode="w+", dtype=np.float32, shape=(n, dim))

    import tqdm
    pairs = [[r["title"], r["content"]] for r in records]
    for i in tqdm.tqdm(range(0, n, batch_size), desc="embed corpus"):
        emb[i:i + batch_size] = enc.encode(pairs[i:i + batch_size], batch_size=batch_size)
    emb.flush()

    index = faiss.IndexFlatIP(dim)
    # add in blocks to bound memory
    for i in range(0, n, 100_000):
        index.add(np.ascontiguousarray(emb[i:i + 100_000]))
    faiss.write_index(index, str(FAISS_INDEX))

    src_counts = {}
    for r in records:
        src_counts[r["source"]] = src_counts.get(r["source"], 0) + 1
    meta = {"n_chunks": n, "dim": dim, "sources": src_counts,
            "retriever": config.RETRIEVER,
            "article_encoder": config.MEDCPT_ARTICLE_ENCODER,
            "query_encoder": config.MEDCPT_QUERY_ENCODER,
            "index": "IndexFlatIP", "max_len": config.MEDCPT_MAX_LEN,
            "provenance": provenance({"step": "build_index"})}
    save_json(meta, META_JSON)
    return meta


# --------------------------------------------------------------------------- #
# Retriever (query side)                                                       #
# --------------------------------------------------------------------------- #
class MedCPTRetriever:
    """Loads the cached index + corpus and retrieves top-k chunks per query."""

    def __init__(self, device: str = "cuda"):
        import faiss
        if not FAISS_INDEX.exists():
            raise FileNotFoundError("Index not built yet — run retrieval.build_index().")
        self.index = faiss.read_index(str(FAISS_INDEX))
        self.corpus = [json.loads(l) for l in open(CORPUS_JSONL)]
        self.qenc = MedCPTEncoder(config.MEDCPT_QUERY_ENCODER, device=device)
        self.meta = json.load(open(META_JSON))

    def encode_queries(self, questions: list[str], batch_size: int = 64):
        return self.qenc.encode(questions, batch_size=batch_size)

    def retrieve(self, questions: list[str], k: int = config.DEFAULT_K,
                 batch_size: int = 64):
        """Return, per question, a list of up to k chunk records with scores."""
        if k <= 0:
            return [[] for _ in questions]
        q = self.encode_queries(questions, batch_size=batch_size)
        scores, idx = self.index.search(np.ascontiguousarray(q), k)
        results = []
        for row_scores, row_idx in zip(scores, idx):
            hits = []
            for s, j in zip(row_scores, row_idx):
                if j < 0:
                    continue
                rec = dict(self.corpus[j])
                rec["score"] = float(s)
                hits.append(rec)
            results.append(hits)
        return results
