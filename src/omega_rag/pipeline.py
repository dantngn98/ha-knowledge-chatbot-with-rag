"""The single entry point used by the UI and the evaluation script.

    pipe = RAGPipeline(Settings.from_env())
    ans = pipe.answer("Is an UP receiver available for the mRIC R?")

RAG request: input guard -> retrieve -> LLM via harness -> output guard.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document

from .config import RetrievalConfig, Settings
from .guards import ESCALATION_MESSAGE, check_question, validate_answer
from .harness import AzureChatClient, Budget, CallRecord, Harness
from .prompts import BASELINE_SYSTEM, JUDGE_SYSTEM, JUDGE_USER, RAG_SYSTEM, RAG_USER
from .retrieval import Index, Source, context_text
from .schemas import BaselineAnswer, JudgeVerdict, RAGAnswer

NOT_FOUND = "Not found in the provided documents."
FAILURE_MESSAGES = {
    "budget_exceeded": "The session budget has been reached, so no further model calls will be made.",
    "content_filtered": "The request was blocked by the model provider's content filter.",
    "schema_error": "The model returned an invalid response. Please try again.",
    "error": "The model call failed after retries. Please try again.",
}


@dataclass
class Answer:
    question: str
    status: str            # answered | not_found | out_of_scope | ungrounded | blocked | dont_know | <call failure>
    answer: str = ""
    citations: list[Source] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    hits: list[Document] = field(default_factory=list)      # retrieved chunks, best first
    sources: list[Source] = field(default_factory=list)     # context actually sent to the model
    retrieval_s: float = 0.0
    total_s: float = 0.0
    call: CallRecord | None = None


class RAGPipeline:
    def __init__(self, settings: Settings, budget: Budget | None = None, verbose: bool = True):
        self.s = settings
        self.harness = Harness(AzureChatClient(settings), settings, budget)
        self.verbose = verbose
        self._indexes: dict[tuple, Index] = {}

    @property
    def budget(self) -> Budget:
        return self.harness.budget

    def index(self, cfg: RetrievalConfig) -> Index:
        key = (cfg.chunk_size, cfg.overlap, cfg.prefix, cfg.variant_headers)
        if key not in self._indexes:
            self._indexes[key] = Index(cfg, self.s.corpus_dir, self.s.index_dir, self.s.embedding_model, self.verbose)
        return self._indexes[key]

    def answer(self, question: str, cfg: RetrievalConfig = RetrievalConfig()) -> Answer:
        if cfg.mode == "none":
            return self.baseline(question)
        t0 = time.perf_counter()
        guard = check_question(question, self.s.max_question_chars)
        if not guard.ok:
            status = "out_of_scope" if guard.code == "clinical_advice" else "blocked"
            return Answer(question, status, guard.message, flags=[guard.code])

        idx = self.index(cfg)
        hits = idx.search(question, cfg)
        sources = idx.context(hits, cfg, self.s.max_context_chars)
        ans = Answer(question, "", hits=hits, sources=sources, retrieval_s=time.perf_counter() - t0)

        parsed, ans.call = self.harness.call(
            "rag", RAG_SYSTEM, RAG_USER.format(context=context_text(sources), question=question.strip()), RAGAnswer)
        if parsed is None:
            ans.status, ans.answer = ans.call.status, FAILURE_MESSAGES.get(ans.call.status, FAILURE_MESSAGES["error"])
            ans.flags = [ans.call.error]
        else:
            check = validate_answer(parsed, sources, question)
            by_id = {s.id: s for s in sources}
            ans.status, ans.flags = check.status, check.flags
            ans.citations = [by_id[i] for i in check.source_ids]
            ans.answer = {"out_of_scope": ESCALATION_MESSAGE, "not_found": NOT_FOUND}.get(ans.status, parsed.answer)
        ans.total_s = time.perf_counter() - t0
        return ans

    def baseline(self, question: str) -> Answer:
        """Prompting only"""
        t0 = time.perf_counter()
        parsed, call = self.harness.call("baseline", BASELINE_SYSTEM, question.strip(), BaselineAnswer)
        ans = Answer(question, call.status, call=call)
        if parsed is None:
            ans.answer = FAILURE_MESSAGES.get(call.status, FAILURE_MESSAGES["error"])
            ans.flags = [call.error]
        else:
            ans.status, ans.answer = parsed.status, parsed.answer
        ans.total_s = time.perf_counter() - t0
        return ans

    def judge(self, question: str, expected: str, answer: str) -> JudgeVerdict | None:
        parsed, _ = self.harness.call("judge", JUDGE_SYSTEM,
                                      JUDGE_USER.format(question=question, expected=expected, answer=answer or "(empty)"),
                                      JudgeVerdict, max_output_tokens=800)
        return parsed
