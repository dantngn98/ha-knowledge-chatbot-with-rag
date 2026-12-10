"""Retrieval over the Chroma index plus a BM25 index on the same chunks.

dense   v1 similarity search
hybrid  dense top-20 + BM25 top-20, fused with Reciprocal Rank Fusion (score = sum 1 / (60 + rank))
Parent-page mode replaces each retrieved chunk with its full source page (deduplicated).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import RetrievalConfig
from .corpus import expand_query
from .ingest import get_embeddings, get_vectorstore, load_chunks

CANDIDATES = 20     # per-retriever pool before fusion
RRF_K = 60          # standard RRF constant
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-+][a-z0-9]+)*\+?")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep part numbers ("p00014593"), decimals and "ai+" intact."""
    return TOKEN_RE.findall(text.lower())


def chunk_id(doc: Document) -> str:
    return f"{doc.metadata['file']}|{doc.metadata['page']}|{doc.metadata['chunk']}"


@dataclass
class Source:
    """A block of text sent to the model. `id` is what the model cites."""
    id: int
    file: str
    page: int
    text: str


class Index:
    def __init__(self, cfg: RetrievalConfig, corpus_dir: Path, index_dir: Path, embedding_model: str,
                 verbose: bool = True):
        self.chunks, self.pages = load_chunks(corpus_dir, cfg.chunk_size, cfg.overlap, cfg.prefix,
                                              cfg.variant_headers)
        self.vs = get_vectorstore(self.chunks, get_embeddings(embedding_model), embedding_model, corpus_dir,
                                  str(index_dir), cfg.chunk_size, cfg.overlap, cfg.prefix,
                                  cfg.variant_headers, verbose)
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])

    def search(self, question: str, cfg: RetrievalConfig) -> list[Document]:
        """Top-k chunks, best first."""
        query = expand_query(question) if cfg.expand_aliases else question
        if cfg.mode == "dense":
            return self.vs.similarity_search(query, k=cfg.k)
        dense = self.vs.similarity_search(query, k=CANDIDATES)
        scores = self.bm25.get_scores(tokenize(query))
        sparse = [self.chunks[i] for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:CANDIDATES]
                  if scores[i] > 0]
        fused: dict[str, float] = {}
        docs: dict[str, Document] = {}
        for pool in (dense, sparse):
            for rank, doc in enumerate(pool, 1):
                cid = chunk_id(doc)
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
                docs[cid] = doc
        return [docs[cid] for cid in sorted(fused, key=lambda c: -fused[c])[:cfg.k]]

    def context(self, hits: list[Document], cfg: RetrievalConfig, max_chars: int) -> list[Source]:
        """Chunks (or their parent pages) in rank order, cut off at max_chars."""
        if cfg.parent_page:
            keys = list(dict.fromkeys((d.metadata["file"], int(d.metadata["page"])) for d in hits))
            blocks = [(f, p, self.pages[(f, p)]) for f, p in keys]
        else:
            blocks = [(d.metadata["file"], int(d.metadata["page"]), d.page_content) for d in hits]
        sources, used = [], 0
        for f, p, text in blocks:
            if used + len(text) > max_chars:
                break
            sources.append(Source(len(sources) + 1, f, p, text))
            used += len(text)
        return sources


def context_text(sources: list[Source]) -> str:
    return "\n\n".join(f'<source id="{s.id}" file="{s.file}" page="{s.page}">\n{s.text}\n</source>'
                       for s in sources)
