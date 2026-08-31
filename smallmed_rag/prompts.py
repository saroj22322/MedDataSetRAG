"""
Prompt templates and answer parsing.

The CoT and RAG templates are VENDORED from MedRAG (Xiong et al. 2024, src/template.py)
so our CoT/RAG conditions match the protocol we replicate. The `direct` template is
ours (the plan's no-retrieval / no-reasoning baseline), kept in the same JSON output
format for a single consistent parser.

Output format for all conditions (MedRAG):
    {"step_by_step_thinking": "...", "answer_choice": "A"}
(direct omits the reasoning field and just asks for "answer_choice").
"""
from __future__ import annotations
import re, json

# --- System prompts ---------------------------------------------------------
# VENDORED from MedRAG (general_cot_system / general_medrag_system):
COT_SYSTEM = ('You are a helpful medical expert, and your task is to answer a multi-choice '
              'medical question. Please first think step-by-step and then choose the answer from '
              'the provided options. Organize your output in a json formatted as Dict{"step_by_step_thinking": '
              'Str(explanation), "answer_choice": Str{A/B/C/...}}. Your responses will be used for '
              'research purposes only, so please have a definite answer.')

RAG_SYSTEM = ('You are a helpful medical expert, and your task is to answer a multi-choice medical '
              'question using the relevant documents. Please first think step-by-step and then choose '
              'the answer from the provided options. Organize your output in a json formatted as '
              'Dict{"step_by_step_thinking": Str(explanation), "answer_choice": Str{A/B/C/...}}. Your '
              'responses will be used for research purposes only, so please have a definite answer.')

# OURS — the plan's "direct" (no retrieval, no reasoning ask) baseline:
DIRECT_SYSTEM = ('You are a helpful medical expert, and your task is to answer a multi-choice medical '
                 'question. Choose the single best answer from the provided options. Organize your output '
                 'in a json formatted as Dict{"answer_choice": Str{A/B/C/...}}. Your responses will be used '
                 'for research purposes only, so please have a definite answer.')


def format_options(options: dict) -> str:
    return "\n".join(f"{k}. {options[k]}" for k in sorted(options.keys()))


def format_context(snippets: list[dict]) -> str:
    """MedRAG context format: 'Document [i] (Title: T) content'."""
    if not snippets:
        return ""
    return "\n".join(
        "Document [{:d}] (Title: {:s}) {:s}".format(i, s.get("title", ""), s.get("content", ""))
        for i, s in enumerate(snippets)
    )


def build_messages(question: str, options: dict, condition: str,
                   snippets: list[dict] | None = None) -> list[dict]:
    """Return chat messages [system, user] for the given condition."""
    opts = format_options(options)
    if condition == "direct":
        user = (f"\nHere is the question:\n{question}\n\n"
                f"Here are the potential choices:\n{opts}\n\n"
                "Directly choose the best answer and generate your output in json:\n")
        return [{"role": "system", "content": DIRECT_SYSTEM},
                {"role": "user", "content": user}]
    if condition == "cot":
        user = (f"\nHere is the question:\n{question}\n\n"
                f"Here are the potential choices:\n{opts}\n\n"
                "Please think step-by-step and generate your output in json:\n")
        return [{"role": "system", "content": COT_SYSTEM},
                {"role": "user", "content": user}]
    if condition == "rag":
        ctx = format_context(snippets or [])
        user = (f"\nHere are the relevant documents:\n{ctx}\n\n"
                f"Here is the question:\n{question}\n\n"
                f"Here are the potential choices:\n{opts}\n\n"
                "Please think step-by-step and generate your output in json:\n")
        return [{"role": "system", "content": RAG_SYSTEM},
                {"role": "user", "content": user}]
    raise ValueError(f"unknown condition {condition!r}")


# --- Answer parsing ---------------------------------------------------------
# A rigorous parser: extract the option letter, and report parse FAILURE rather
# than silently defaulting to "A" (MedRAG's locate_answer defaults to "A", which
# our protocol explicitly avoids so formatting failures are not scored as wrong-A).

_LETTER_PATTERNS = [
    r'"answer_choice"\s*:\s*"?\(?\s*([A-Z])',   # JSON field (primary)
    r"answer_choice\s*[:=]\s*\(?\s*([A-Z])",
    r"\banswer\s*(?:is|:)\s*\(?\s*([A-Z])\b",
    r"^\s*\(?([A-Z])\)?\s*$",                     # bare letter
    r"^\s*\(?([A-Z])\)?[\.\):,\"/]",              # leading 'A.' 'A)' 'A:' etc.
    r"[Oo]ption\s*\(?([A-Z])\)?",
    r":\s*\(?([A-Z])\)?",
]


def parse_answer(text: str, valid_letters: list[str]) -> tuple[str | None, bool]:
    """
    Return (letter, parsed_ok). parsed_ok=False means no valid option letter could
    be extracted (a genuine parse failure — tracked separately, not scored as a
    specific wrong answer).
    """
    valid = set(valid_letters)

    # 1) Try strict JSON first (the requested format).
    for m in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        ac = obj.get("answer_choice")
        if isinstance(ac, str):
            mm = re.search(r"([A-Za-z])", ac)
            if mm and mm.group(1).upper() in valid:
                return mm.group(1).upper(), True

    # 2) Regex fallbacks over the whole text.
    for pat in _LETTER_PATTERNS:
        for mm in re.finditer(pat, text, re.MULTILINE):
            L = mm.group(1).upper()
            if L in valid:
                return L, True

    # 3) Last resort: a lone valid letter as a standalone token anywhere.
    for mm in re.finditer(r"\b([A-Z])\b", text):
        if mm.group(1) in valid:
            return mm.group(1), True

    return None, False
