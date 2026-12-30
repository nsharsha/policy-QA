"""Citation checks: every claim must cite, and only sections that were actually retrieved."""
import re

from .schemas import SECTION_ID, LLMOutput

_BRACKET = re.compile(r"\[(?:41 CFR|§)[^\]]*\]")


def inline_ids(text):
    """Section ids cited inline, e.g. [41 CFR 301-11.17], [41 CFR 301-11.11(a)] or [41 CFR 301-11.1, 301-11.2]."""
    return {i for b in _BRACKET.findall(text or "") for i in SECTION_ID.findall(b)}


def validate(out: LLMOutput, retrieved_ids):
    """Return (ok, problems) for a non-refused model output."""
    problems = []
    retrieved = set(retrieved_ids)
    inline = inline_ids(out.answer)
    if not inline:
        problems.append("the answer has no inline citation like [41 CFR 301-11.17]")
    unknown = (inline | set(out.citations)) - retrieved
    if unknown:
        problems.append("these cited sections are not in the context: " + ", ".join(sorted(unknown)))
    return not problems, problems
