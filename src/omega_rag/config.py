"""Settings from .env (credentials, prices, limits) and the per-request retrieval config."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


@dataclass(frozen=True)
class Settings:
    azure_endpoint: str = ""
    azure_api_key: str = ""
    chat_deployment: str = "gpt-6-luna"
    temperature: float | None = None          # None = not sent (the deployment rejects it)
    reasoning_effort: str | None = None
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    price_input_per_1m: float = 0.0           # USD per 1M tokens, for cost and the $ budget
    price_output_per_1m: float = 0.0
    max_output_tokens: int = 2000             # includes reasoning tokens
    max_context_chars: int = 16000            # cap on retrieved text sent to the model
    max_question_chars: int = 1000
    session_budget_usd: float = 1.00
    max_attempts: int = 4                     # transport attempts per call, including retries
    request_timeout_s: float = 120.0
    corpus_dir: Path = PROJECT_ROOT / "corpus"
    index_dir: Path = PROJECT_ROOT / "chroma_db"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            azure_endpoint=_env("AZURE_OPENAI_ENDPOINT"),
            azure_api_key=_env("AZURE_OPENAI_API_KEY"),
            chat_deployment=_env("AZURE_CHAT_DEPLOYMENT", "gpt-6-luna"),
            temperature=float(_env("LLM_TEMPERATURE")) if _env("LLM_TEMPERATURE") else None,
            reasoning_effort=_env("REASONING_EFFORT") or None,
            embedding_model=_env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            price_input_per_1m=float(_env("PRICE_INPUT_PER_1M", "0")),
            price_output_per_1m=float(_env("PRICE_OUTPUT_PER_1M", "0")),
            max_output_tokens=int(_env("MAX_OUTPUT_TOKENS", "2000")),
            max_context_chars=int(_env("MAX_CONTEXT_CHARS", "16000")),
            session_budget_usd=float(_env("SESSION_BUDGET_USD", "1.00")),
            index_dir=Path(_env("INDEX_DIR", str(PROJECT_ROOT / "chroma_db"))),
        )

    def azure_base_url(self) -> str:
        ep = self.azure_endpoint.rstrip("/")
        return ep + "/" if ep.endswith("/openai/v1") else ep + "/openai/v1/"


@dataclass(frozen=True)
class RetrievalConfig:
    """mode: "dense" (v1), "hybrid" (BM25 + dense, RRF) or "none" (prompting only).
    The last four fields change the index; a new combination builds a new Chroma collection."""
    mode: str = "hybrid"
    k: int = 4
    parent_page: bool = True                  # send each hit's full page instead of the chunk
    expand_aliases: bool = True
    chunk_size: int = 800
    overlap: int = 120
    prefix: bool = True
    variant_headers: bool = True

    def with_(self, **kw) -> "RetrievalConfig":
        return replace(self, **kw)

    @property
    def name(self) -> str:
        if self.mode == "none":
            return "no_retrieval"
        return f"{self.mode}_{'page' if self.parent_page else 'chunk'}_k{self.k}"


# v1 replica: dense retrieval over chunks, title header only, no aliases.
V1_CONFIG = RetrievalConfig(mode="dense", parent_page=False, expand_aliases=False, variant_headers=False)
