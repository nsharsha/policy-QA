"""Citation checks: every claim must cite, and only sections that were actually retrieved."""
import re

from .schemas import SECTION_ID, LLMOutput

_INLINE = re.compile(r"\[41 CFR (" + SECTION_ID.pattern + r")\]")


def inline_ids(text):
    return set(_INLINE.findall(text or ""))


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
