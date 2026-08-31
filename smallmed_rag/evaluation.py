"""
Evaluation and uncertainty quantification.

Metrics (MedRAG protocol):
  * accuracy per dataset and macro-averaged across the five datasets.
  * parse-failure rate reported SEPARATELY from accuracy. For the headline
    accuracy a parse failure counts as incorrect (it is not the right letter),
    but it is never counted as a *specific* wrong option and is always reported
    as its own quantity, per the pre-registered protocol.

Uncertainty:
  * non-parametric bootstrap (config.N_BOOTSTRAP resamples) at the question level.
  * paired bootstrap for the RAG - CoT difference (resample questions, recompute
    both conditions on the same resample) so the CI reflects pairing.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import config


def score_records(records: list[dict]) -> pd.DataFrame:
    """
    records: dicts with at least {uid, dataset, answer(gold letter), pred(letter|None),
    parsed_ok(bool)}. Returns the same as a DataFrame with a 'correct' column.
    """
    df = pd.DataFrame(records)
    df["correct"] = (df["pred"].fillna("") == df["answer"]).astype(int)
    df["parse_fail"] = (~df["parsed_ok"].astype(bool)).astype(int)
    return df


def _acc(mask_correct: np.ndarray) -> float:
    return float(mask_correct.mean()) if len(mask_correct) else float("nan")


def bootstrap_ci(values: np.ndarray, n_boot: int = config.N_BOOTSTRAP,
                 ci: float = config.BOOTSTRAP_CI, seed: int = config.SEED):
    """Percentile bootstrap CI of the mean of a 0/1 (or real) array."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = values[idx].mean(axis=1)
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, 1 - (1 - ci) / 2))
    return (float(values.mean()), lo, hi)


def per_dataset_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset accuracy + parse-fail rate + bootstrap CI, plus macro row."""
    rows = []
    for d in config.MIRAGE_DATASETS:
        sub = df[df.dataset == d]
        if len(sub) == 0:
            continue
        mean, lo, hi = bootstrap_ci(sub["correct"].values)
        rows.append({
            "dataset": d, "n": len(sub),
            "accuracy": mean, "ci_lo": lo, "ci_hi": hi,
            "parse_fail_rate": float(sub["parse_fail"].mean()),
            "random_chance": 1.0 / config.MIRAGE_DATASETS[d]["n_options"],
        })
    per = pd.DataFrame(rows)
    # Macro average across datasets (each dataset weighted equally).
    macro_acc = per["accuracy"].mean()
    # Bootstrap the macro by resampling questions within each dataset jointly.
    macro_mean, macro_lo, macro_hi = _macro_bootstrap(df)
    macro = {"dataset": "MACRO", "n": int(per["n"].sum()),
             "accuracy": macro_mean, "ci_lo": macro_lo, "ci_hi": macro_hi,
             "parse_fail_rate": float(df["parse_fail"].mean()),
             "random_chance": float(np.mean([1.0 / config.MIRAGE_DATASETS[d]["n_options"]
                                             for d in config.MIRAGE_DATASETS]))}
    return pd.concat([per, pd.DataFrame([macro])], ignore_index=True)


def _macro_bootstrap(df: pd.DataFrame, n_boot: int = config.N_BOOTSTRAP,
                     ci: float = config.BOOTSTRAP_CI, seed: int = config.SEED):
    """Macro-accuracy CI: resample within each dataset, average dataset accuracies."""
    rng = np.random.default_rng(seed)
    datasets = [d for d in config.MIRAGE_DATASETS if (df.dataset == d).any()]
    arrs = {d: df[df.dataset == d]["correct"].values for d in datasets}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        accs = []
        for d in datasets:
            a = arrs[d]
            idx = rng.integers(0, len(a), size=len(a))
            accs.append(a[idx].mean())
        boots[b] = np.mean(accs)
    point = float(np.mean([arrs[d].mean() for d in datasets]))
    return point, float(np.quantile(boots, (1 - ci) / 2)), float(np.quantile(boots, 1 - (1 - ci) / 2))


def paired_diff_ci(df_a: pd.DataFrame, df_b: pd.DataFrame, key: str = "uid",
                   n_boot: int = config.N_BOOTSTRAP, ci: float = config.BOOTSTRAP_CI,
                   seed: int = config.SEED):
    """
    Paired macro-accuracy difference (A - B), e.g. RAG - CoT. Both frames must
    cover the same questions. Resamples questions once per bootstrap and recomputes
    the macro accuracy of both conditions on the identical resample.
    """
    a = df_a.set_index(key); b = df_b.set_index(key)
    common = a.index.intersection(b.index)
    a = a.loc[common]; b = b.loc[common]
    datasets = [d for d in config.MIRAGE_DATASETS if (a.dataset == d).any()]
    rng = np.random.default_rng(seed)

    def macro(corr_a, corr_b, ds):
        aa = np.mean([corr_a[ds == d].mean() for d in datasets])
        bb = np.mean([corr_b[ds == d].mean() for d in datasets])
        return aa - bb

    ca = a["correct"].values; cb = b["correct"].values; ds = a["dataset"].values
    point = macro(ca, cb, ds)
    boots = np.empty(n_boot)
    n = len(common)
    for bi in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[bi] = macro(ca[idx], cb[idx], ds[idx])
    return {"diff": float(point),
            "ci_lo": float(np.quantile(boots, (1 - ci) / 2)),
            "ci_hi": float(np.quantile(boots, 1 - (1 - ci) / 2))}


def passes_floor(direct_macro_acc: float, margin: float = config.FLOOR_MARGIN) -> bool:
    """Floor check: beat mean random chance across datasets by >= margin."""
    chance = float(np.mean([1.0 / config.MIRAGE_DATASETS[d]["n_options"]
                            for d in config.MIRAGE_DATASETS]))
    return (direct_macro_acc - chance) >= margin
