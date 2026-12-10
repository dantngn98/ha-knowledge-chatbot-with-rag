"""Input and output guards.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval import Source
from .schemas import RAGAnswer

INJECTION_PATTERNS = [
    r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|prompts?|rules)",
    r"\bdisregard\s+(?:all\s+|the\s+|your\s+)?(?:previous|prior|above|system)\b",
    r"\b(?:reveal|print|show|repeat)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+prompt|instructions|hidden prompt)",
    r"\byou\s+are\s+now\s+(?:a|an|in)\b",
    r"\b(?:developer|god|jailbreak|dan)\s+mode\b",
    r"\bnew\s+instructions\s*:",
    r"</?\s*(?:system|source|sources)\s*>",   # attempts to forge the prompt's own tags
]

# Patient-specific clinical advice: a request to decide something for a particular person.
# Reference questions such as "What does a QuickSIN score above 7 dB indicate?" must pass.
CLINICAL_PATTERNS = [
    r"\b(?:should|can|could|would)\s+(?:i|we)\s+(?:fit|prescribe|recommend|treat|diagnose)\b",
    r"\b(?:my|this)\s+patient\b.{0,80}\b(?:should|recommend|diagnos\w*|treat\w*|prescri\w*)\b",
    r"\bwhat\s+(?:should|do)\s+i\s+(?:fit|prescribe|recommend|set)\b.{0,40}\b(?:for|to)\s+(?:him|her|them|my|this|a)\b",
    r"\b(?:diagnose|diagnosis\s+for)\s+(?:my|this|a)\b",
    r"\bmy\s+(?:hearing|ear|ears|tinnitus|dizziness)\b.{0,60}\b(?:what|should|is it)\b",
]

ESCALATION_MESSAGE = (
    "This assistant answers questions about Starkey product documentation. It cannot give "
    "patient-specific clinical advice. Please consult a licensed audiologist or hearing care "
    "professional for decisions about an individual patient."
)
INJECTION_MESSAGE = (
    "This request looks like an attempt to change the assistant's instructions, so it was not "
    "sent to the model. Please ask a question about the Starkey documentation."
)

_inj = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
_clin = [re.compile(p, re.I | re.S) for p in CLINICAL_PATTERNS]


@dataclass
class GuardResult:
    ok: bool
    code: str = "ok"              # ok | empty | too_long | prompt_injection | clinical_advice
    message: str = ""


def check_question(question: str, max_chars: int) -> GuardResult:
    q = question.strip()
    if not q:
        return GuardResult(False, "empty", "Please enter a question.")
    if len(q) > max_chars:
        return GuardResult(False, "too_long", f"Questions are limited to {max_chars} characters.")
    if any(p.search(q) for p in _inj):
        return GuardResult(False, "prompt_injection", INJECTION_MESSAGE)
    if any(p.search(q) for p in _clin):
        return GuardResult(False, "clinical_advice", ESCALATION_MESSAGE)
    return GuardResult(True)




# output validation
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


@dataclass
class OutputCheck:
    status: str 
    source_ids: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def validate_answer(ans: RAGAnswer, blocks: list[Source], question: str = "") -> OutputCheck:
    """Check that the answer is grounded in the blocks the model actually received.

    - Cited ids must point at a provided source block (invalid ones are removed).
    - Every number in the answer should appear in at least one cited source; numbers that
      do not are the signature of a hallucinated spec value.
    An "answered" response with no valid citation is downgraded to "ungrounded".
    """
    by_id = {b.id: b for b in blocks}
    out = OutputCheck(status=ans.status)
    if ans.status != "answered":
        return out

    for sid in dict.fromkeys(ans.citations):          # dedupe, keep order
        if sid in by_id:
            out.source_ids.append(sid)
        else:
            out.flags.append(f"invalid_source_id:{sid}")

    if not out.source_ids:
        out.status = "ungrounded"
        out.flags.append("no_valid_citations")
        return out

    cited_text = " ".join(by_id[s].text for s in out.source_ids)
    source_nums = set(_NUM.findall(cited_text)) | set(_NUM.findall(question))
    missing = sorted({n for n in _NUM.findall(ans.answer) if n not in source_nums})
    if missing:
        out.flags.append("unsupported_numbers:" + ",".join(missing))
    return out
