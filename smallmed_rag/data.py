"""
MIRAGE benchmark loading and the pre-registered stratified subsample.

MIRAGE (Xiong et al. 2024) ships as a single benchmark.json: a dict of five
datasets, each a dict keyed by question id, each value:
    {"question": str, "options": {"A": str, ...}, "answer": "A"/"B"/...}

We flatten this into uniform records and draw ONE seeded, balanced subsample
(300 per dataset = 1500), frozen to disk as an explicit list of uids so the
exact evaluation set is reproducible and auditable.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

BENCHMARK_JSON = config.MIRAGE_DIR / "benchmark.json"
SUBSAMPLE_UIDS = config.MIRAGE_DIR / "subsample_uids.json"
SUBSAMPLE_PARQUET = config.MIRAGE_DIR / "subsample.parquet"


@dataclass(frozen=True)
class QAItem:
    uid: str            # "<dataset>_<qid>", globally unique, stable
    dataset: str        # one of config.MIRAGE_DATASETS
    qid: str            # original id within the dataset
    question: str
    options: dict        # {"A": text, ...}
    answer: str         # correct option letter
    n_options: int

    @property
    def option_letters(self) -> list[str]:
        return sorted(self.options.keys())


def load_mirage(path: Path | str = BENCHMARK_JSON) -> list[QAItem]:
    """Load MIRAGE benchmark.json into a flat list of QAItem records."""
    raw = json.load(open(path))
    items: list[QAItem] = []
    for dataset, qmap in raw.items():
        for qid, ex in qmap.items():
            opts = ex["options"]
            items.append(
                QAItem(
                    uid=f"{dataset}_{qid}",
                    dataset=dataset,
                    qid=qid,
                    question=ex["question"],
                    options=opts,
                    answer=ex["answer"],
                    n_options=len(opts),
                )
            )
    return items


def to_frame(items: list[QAItem]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(x) for x in items])
    return df


def build_stratified_subsample(
    items: list[QAItem],
    total: int = config.SUBSAMPLE_TOTAL,
    seed: int = config.SEED,
) -> list[str]:
    """
    Draw a balanced stratified subsample (equal per-dataset target) and return
    the sorted list of uids. Deterministic given (items, total, seed).

    Balanced: total // n_datasets per dataset; if a dataset has fewer questions
    than the target, take all of it (never oversample) and the shortfall is left
    as-is (reported, not silently reallocated).
    """
    datasets = list(config.MIRAGE_DATASETS.keys())
    per = total // len(datasets)
    rng = np.random.default_rng(seed)

    chosen: list[str] = []
    by_ds: dict[str, list[QAItem]] = {d: [] for d in datasets}
    for it in items:
        by_ds[it.dataset].append(it)

    for d in datasets:
        pool = sorted(by_ds[d], key=lambda x: x.uid)   # stable order before sampling
        k = min(per, len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        chosen.extend(pool[i].uid for i in idx)

    return sorted(chosen)


def freeze_subsample(items: list[QAItem], uids: list[str]) -> pd.DataFrame:
    """Write the subsample uid list + a parquet of the full records to disk.

    IMPORTANT: options are stored as a JSON STRING, not a dict column. Parquet
    unifies a dict column's fields across all rows, which would inject phantom
    keys (e.g. a null 'D') into the 3-option pubmedqa and 2-option bioasq rows and
    corrupt both the prompt and the option set. JSON-string storage avoids this.
    """
    uidset = set(uids)
    sub = [x for x in items if x.uid in uidset]
    json.dump(sorted(uids), open(SUBSAMPLE_UIDS, "w"), indent=2)
    df = to_frame(sub)
    df["options"] = df["options"].apply(json.dumps)   # store as JSON string
    df.to_parquet(SUBSAMPLE_PARQUET, index=False)
    return df


def load_subsample() -> pd.DataFrame:
    """Load the frozen subsample records (raises if not yet frozen)."""
    if not SUBSAMPLE_PARQUET.exists():
        raise FileNotFoundError(
            f"Subsample not frozen yet: {SUBSAMPLE_PARQUET}. Run notebook 00 first."
        )
    df = pd.read_parquet(SUBSAMPLE_PARQUET)
    if df["options"].dtype == object and df["options"].map(lambda v: isinstance(v, str)).all():
        df["options"] = df["options"].apply(json.loads)
    return df


def _clean_options(opts) -> dict:
    """Drop null-valued keys (defensive against any legacy phantom options)."""
    return {k: v for k, v in dict(opts).items() if v is not None}


def subsample_items() -> list[QAItem]:
    """Frozen subsample as QAItem list."""
    df = load_subsample()
    out = []
    for r in df.itertuples(index=False):
        opts = _clean_options(r.options)
        out.append(QAItem(
            uid=r.uid, dataset=r.dataset, qid=r.qid, question=r.question,
            options=opts, answer=r.answer, n_options=len(opts),
        ))
    return out
