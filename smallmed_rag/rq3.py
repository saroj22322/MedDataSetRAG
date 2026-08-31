"""
RQ3 — lost-in-the-middle and distractor-noise scenario construction.

MIRAGE has no annotated gold passage, so we use a documented PROXY: the single
most-relevant retrieved snippet (MedCPT rank-1) is the "gold" snippet, and the
lower-ranked retrieved snippets (ranks 2..N+1) are the distractors. This mirrors
MedRAG's own position analysis, which permutes snippets within the retrieved set,
and matches the plan's framing. Limitation (stated): we cannot verify the gold
snippet actually contains the answer, so RQ3 measures position/noise sensitivity
of retrieval-conditioned reading, not of a guaranteed-answer-bearing passage.

Two analyses (config grids):
  * POSITION: fix #distractors, place gold at {first, middle, last}. Lost-in-the-
    middle predicts a dip when gold is in the middle.
  * NOISE:    fix gold at 'first', vary #distractors in {1,2,4,8,16}. Tests how much
    irrelevant context a small reader tolerates before accuracy collapses.

Each scenario yields an explicitly ORDERED snippet list per question, fed to
runner.run_custom_rag (which does not re-sort). Tags are stable and descriptive.
"""
from __future__ import annotations
from . import config

# Fixed design points (pre-registered).
POSITION_N_DISTRACTORS = 8          # context = gold + 8 distractors (9 snippets)
NOISE_POSITION = "first"            # gold anchored first while varying noise


def _place(gold: dict, distractors: list[dict], position: str) -> list[dict]:
    d = list(distractors)
    if position == "first":
        return [gold] + d
    if position == "last":
        return d + [gold]
    if position == "middle":
        h = len(d) // 2
        return d[:h] + [gold] + d[h:]
    raise ValueError(position)


def build_ordered(items, snips_by_uid: dict, position: str, n_distractors: int):
    """
    Return {uid: ordered_snippet_list} for one (position, n_distractors) scenario.
    Questions with too few retrieved snippets to supply gold+n_distractors are
    still included with as many distractors as available (reported).
    """
    out = {}
    for it in items:
        R = snips_by_uid.get(it.uid, [])
        if not R:
            out[it.uid] = []
            continue
        gold = R[0]
        distractors = R[1:1 + n_distractors]
        out[it.uid] = _place(gold, distractors, position)
    return out


def position_tag(position: str, n_distractors: int) -> str:
    return f"rq3_pos-{position}_nd{n_distractors}"


def scenarios():
    """Yield (kind, position, n_distractors, tag) for the pre-registered RQ3 grid."""
    # Position analysis at fixed noise.
    for pos in config.RQ3_POSITIONS:
        yield ("position", pos, POSITION_N_DISTRACTORS, position_tag(pos, POSITION_N_DISTRACTORS))
    # Noise analysis at fixed (first) position; skip nd already covered above.
    for nd in config.RQ3_N_DISTRACTORS:
        if nd == POSITION_N_DISTRACTORS:
            continue
        yield ("noise", NOISE_POSITION, nd, position_tag(NOISE_POSITION, nd))
