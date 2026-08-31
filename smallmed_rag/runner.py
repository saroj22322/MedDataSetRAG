"""
Experiment runner: compose retrieval + reader + parsing into scored records.

One function, `run_condition`, produces the raw per-question outputs for a given
(model, condition, k). Retrieval is done ONCE per k and cached, so the k-sweep and
the three conditions reuse the same retrieved snippets (retrieval is model-agnostic).

All raw generations are saved to disk (results/raw/) so accuracy can be re-scored
without re-running any model — the expensive step is never repeated.
"""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

from . import config, prompts
from .reproducibility import provenance, save_json

RAW_DIR = config.RESULTS_DIR / "raw"
RETR_CACHE = config.RESULTS_DIR / "retrieval_cache"


# --------------------------------------------------------------------------- #
# Retrieval cache (model-independent)                                          #
# --------------------------------------------------------------------------- #
def retrieve_for_subsample(items, k_max: int, retriever=None):
    """
    Retrieve top-k_max snippets for every subsample question, cached to disk keyed
    by k_max. Returns {uid: [snippet, ...]} (each snippet has title/content/score).
    """
    RETR_CACHE.mkdir(parents=True, exist_ok=True)
    cache_fp = RETR_CACHE / f"medcpt_top{k_max}.json"
    if cache_fp.exists():
        return json.load(open(cache_fp))
    from .retrieval import MedCPTRetriever
    retriever = retriever or MedCPTRetriever()
    questions = [it.question for it in items]
    hits = retriever.retrieve(questions, k=k_max)
    out = {it.uid: [{"title": h["title"], "content": h["content"],
                     "id": h.get("id"), "source": h.get("source"), "score": h.get("score")}
                    for h in hs]
           for it, hs in zip(items, hits)}
    save_json(out, cache_fp)
    return out


# --------------------------------------------------------------------------- #
# Generation for one (model, condition, k)                                     #
# --------------------------------------------------------------------------- #
def _raw_path(model_label: str, condition: str, k: int) -> Path:
    return RAW_DIR / f"{model_label}__{condition}__k{k}.json"


def _raw_path_tag(model_label: str, tag: str) -> Path:
    return RAW_DIR / f"{model_label}__{tag}.json"


def run_custom_rag(model_label: str, hf_id: str, items, ordered_snippets_by_uid: dict,
                   tag: str, reader=None, batch_size: int = 16,
                   max_new_tokens: int | None = None, force: bool = False):
    """
    RAG generation with an EXPLICITLY ordered snippet list per question (used by RQ3
    to place a gold snippet at a controlled position among distractors). `tag` names
    the scenario (e.g. 'rq3_pos-middle_nd8'). Caches raw generations; returns scored df.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_fp = _raw_path_tag(model_label, tag)
    if raw_fp.exists() and not force:
        raw = json.load(open(raw_fp))
    else:
        from .reader import Reader, GenConfig
        own = reader is None
        reader = reader or Reader(hf_id)
        msgs = [prompts.build_messages(it.question, it.options, "rag",
                                       ordered_snippets_by_uid.get(it.uid, []))
                for it in items]
        gen = GenConfig(batch_size=batch_size,
                        max_new_tokens=max_new_tokens or config.GEN_MAX_NEW_TOKENS)
        texts = reader.generate(msgs, gen=gen, show_progress=True)
        raw = {"model": model_label, "hf_id": hf_id, "tag": tag,
               "provenance": provenance({"model": model_label, "tag": tag}),
               "outputs": [{"uid": it.uid, "text": t} for it, t in zip(items, texts)]}
        save_json(raw, raw_fp)
        if own:
            reader.close()

    by_uid = {it.uid: it for it in items}
    from .evaluation import score_records
    records = []
    for o in raw["outputs"]:
        it = by_uid[o["uid"]]
        pred, ok = prompts.parse_answer(o["text"], it.option_letters)
        records.append({"uid": it.uid, "dataset": it.dataset, "answer": it.answer,
                        "pred": pred, "parsed_ok": ok})
    return score_records(records)


def run_condition(model_label: str, hf_id: str, items, condition: str,
                  k: int = 0, reader=None, snippets_by_uid: dict | None = None,
                  batch_size: int = 16, max_new_tokens: int | None = None,
                  force: bool = False) -> pd.DataFrame:
    """
    Run one condition for one model over the subsample. Returns scored DataFrame.
    Caches raw generations; re-scoring is free.
    condition: 'direct' | 'cot' | 'rag'. k is #snippets (rag only).
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_fp = _raw_path(model_label, condition, k)

    if raw_fp.exists() and not force:
        raw = json.load(open(raw_fp))
    else:
        from .reader import Reader, GenConfig
        own_reader = reader is None
        reader = reader or Reader(hf_id)
        # Build messages.
        msgs = []
        for it in items:
            snips = None
            if condition == "rag":
                snips = (snippets_by_uid or {}).get(it.uid, [])[:k]
            msgs.append(prompts.build_messages(it.question, it.options, condition, snips))
        gen = GenConfig(batch_size=batch_size,
                        max_new_tokens=max_new_tokens or config.GEN_MAX_NEW_TOKENS)
        texts = reader.generate(msgs, gen=gen, show_progress=True)
        raw = {"model": model_label, "hf_id": hf_id, "condition": condition, "k": k,
               "provenance": provenance({"model": model_label, "condition": condition, "k": k}),
               "outputs": [{"uid": it.uid, "text": t} for it, t in zip(items, texts)]}
        save_json(raw, raw_fp)
        if own_reader:
            reader.close()

    # Score (cheap; always recomputed from raw text).
    by_uid = {it.uid: it for it in items}
    records = []
    for o in raw["outputs"]:
        it = by_uid[o["uid"]]
        pred, ok = prompts.parse_answer(o["text"], it.option_letters)
        records.append({"uid": it.uid, "dataset": it.dataset, "answer": it.answer,
                        "pred": pred, "parsed_ok": ok})
    from .evaluation import score_records
    return score_records(records)
