"""
Verified-gold RQ3 on BioASQ (Section 4.6 of the paper).

Removes the top-retrieved-snippet PROXY used by the main RQ3: for each BioASQ
question we fetch its SOURCE PubMed abstract (the article the question was written
from, answer-bearing by construction) and inject it as a verified gold passage at
controlled positions among the question's retrieved Textbooks/StatPearls distractors.
Answers two things at once: (i) can small readers use good evidence? (ii) is there a
lost-in-the-middle effect when the gold is guaranteed?

Repo-native: uses `config` paths and the retrieval cache built by notebook 01.
Reuses `reader`, `prompts`, `evaluation`. Writes only under results/rq3_gold/.
Run it from notebook `07_rq3_verified_gold.ipynb` (after 00 and 01).
"""
from __future__ import annotations
import json, sys, time, urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

from . import config, prompts, runner
from .data import subsample_items
from .evaluation import bootstrap_ci

RESULTS   = config.RESULTS_DIR / "rq3_gold"
RAW       = RESULTS / "raw"
GOLD_FP   = config.DATA_DIR / "gold" / "bioasq_gold.json"
BENCHMARK = config.MIRAGE_DIR / "benchmark.json"
RETR_CACHE = runner.RETR_CACHE / f"medcpt_top{max(config.RQ2_K_GRID)}.json"

MODELS = [   # 6 readers across the three families (same as main RQ3), fast -> slow
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 0.5),
    ("Gemma2-2B",    "google/gemma-2-2b-it",       2.6),
    ("Qwen2.5-3B",   "Qwen/Qwen2.5-3B-Instruct",   3.0),
    ("Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct", 3.0),
    ("Qwen2.5-7B",   "Qwen/Qwen2.5-7B-Instruct",   7.0),
    ("Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", 8.0),
]
POSITIONS, POS_ND = ["first", "middle", "last"], 8
NOISE_ND = [0, 1, 2, 4, 8, 16]
GOLD_MAX, DISTR_MAX, NCBI_SLEEP = 1500, 500, 0.34

for _d in (RESULTS, RAW, GOLD_FP.parent):
    _d.mkdir(parents=True, exist_ok=True)


# ---------- gold passages (source PubMed abstracts) ------------------------- #
def _efetch(pmid):
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
           + urllib.parse.urlencode({"db": "pubmed", "id": str(pmid),
                                     "rettype": "xml", "retmode": "xml"}))
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            art = ET.fromstring(r.read().decode("utf-8", "replace")).find(".//Article")
        if art is None:
            return None
        te = art.find("ArticleTitle")
        title = "".join(te.itertext()).strip() if te is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            t = "".join(ab.itertext()).strip()
            if t:
                parts.append((ab.get("Label") + ": " + t) if ab.get("Label") else t)
        ab = " ".join(parts).strip()
        return {"title": title, "abstract": ab} if ab else None
    except Exception:
        return None


def build_gold(force=False):
    if GOLD_FP.exists() and not force:
        return json.load(open(GOLD_FP))
    bench = json.load(open(BENCHMARK))["bioasq"]
    items = [it for it in subsample_items() if it.dataset == "bioasq"]
    print(f"Fetching source abstracts for {len(items)} BioASQ questions...")
    gold = {}
    for i, it in enumerate(items):
        pmids = bench.get(it.qid, {}).get("PMID") or []
        if isinstance(pmids, (int, str)):
            pmids = [pmids]
        for pmid in pmids:
            rec = _efetch(pmid); time.sleep(NCBI_SLEEP)
            if rec:
                gold[it.uid] = {"title": rec["title"], "content": rec["abstract"][:GOLD_MAX],
                                "source": "pubmed_gold", "pmid": str(pmid)}
                break
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(items)}  ({len(gold)} gold)")
    json.dump(gold, open(GOLD_FP, "w"))
    print(f"gold ready: {len(gold)}/{len(items)} -> {GOLD_FP}")
    return gold


# ---------- scenario construction ------------------------------------------ #
def _cap(s, n):
    return {"title": s.get("title", ""), "content": (s.get("content", "") or "")[:n]}


def _place(gold, distr, pos):
    if pos == "first":  return [gold] + distr
    if pos == "last":   return distr + [gold]
    h = len(distr) // 2
    return distr[:h] + [gold] + distr[h:]


def build_ordered(items, gold, distr, pos, nd):
    out = {}
    for it in items:
        g = gold.get(it.uid)
        if not g:
            continue
        dsel = [_cap(s, DISTR_MAX) for s in distr.get(it.uid, [])[:nd]]
        out[it.uid] = _place(_cap(g, GOLD_MAX), dsel, pos) if nd else [_cap(g, GOLD_MAX)]
    return out


def scenarios():
    for p in POSITIONS:
        yield (p, POS_ND, f"rq3gold_pos-{p}_nd{POS_ND}")
    for nd in NOISE_ND:
        if nd != POS_ND:
            yield ("first", nd, f"rq3gold_pos-first_nd{nd}")


# ---------- run + score ----------------------------------------------------- #
def _summ(recs):
    import numpy as np
    c = np.array([r["correct"] for r in recs], float)
    m, lo, hi = bootstrap_ci(c)
    pf = float(np.mean([0 if r["ok"] else 1 for r in recs])) if recs else float("nan")
    return {"n": len(recs), "acc": round(m, 4), "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4), "parse_fail": round(pf, 4)}


def run_all(force=False):
    """Run the full grid; resumable (cached per model x scenario). Writes summary JSON."""
    from .reader import Reader, GenConfig
    if not RETR_CACHE.exists():
        raise FileNotFoundError(f"retrieval cache missing: {RETR_CACHE}. Run notebook 01 first.")
    gold = build_gold()
    distr = json.load(open(RETR_CACHE))
    items = [it for it in subsample_items() if it.dataset == "bioasq" and it.uid in gold]
    by_uid = {it.uid: it for it in items}
    print(f"BioASQ with verified gold: {len(items)}")
    scen = list(scenarios())
    for label, hf_id, pB in MODELS:
        todo = [s for s in scen if not (RAW / f"{label}__{s[2]}.json").exists()]
        if not todo and not force:
            print(f"[{label}] cached"); continue
        reader = Reader(hf_id, params_B=pB)
        try:
            for pos, nd, tag in (scen if force else todo):
                ordered = build_ordered(items, gold, distr, pos, nd)
                used = [it for it in items if it.uid in ordered]
                fp = RAW / f"{label}__{tag}.json"
                if fp.exists() and not force:
                    continue
                msgs = [prompts.build_messages(it.question, it.options, "rag", ordered[it.uid])
                        for it in used]
                texts = reader.generate(msgs, gen=GenConfig(), show_progress=True)
                json.dump({"model": label, "tag": tag,
                           "outputs": [{"uid": it.uid, "text": t} for it, t in zip(used, texts)]},
                          open(fp, "w"))
                print(f"[{label}] {tag} done ({len(used)} q)")
        finally:
            reader.close()
    return summarize(by_uid)


def summarize(by_uid=None):
    if by_uid is None:
        by_uid = {it.uid: it for it in subsample_items() if it.dataset == "bioasq"}
    summary = {}
    for label, _h, _p in MODELS:
        cells = {}
        for fp in sorted(RAW.glob(f"{label}__rq3gold_*.json")):
            raw = json.load(open(fp)); recs = []
            for o in raw["outputs"]:
                it = by_uid.get(o["uid"])
                if it is None:
                    continue
                pred, ok = prompts.parse_answer(o["text"], it.option_letters)
                recs.append({"correct": int((pred or "") == it.answer), "ok": ok})
            cells[raw["tag"]] = _summ(recs)
        if cells:
            summary[label] = cells
    json.dump(summary, open(RESULTS / "rq3gold_summary.json", "w"), indent=1)
    return summary
