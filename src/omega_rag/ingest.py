"""PDF ingestion, carried over from (rag_eval.py) with two additions:

1. Variant headers: page-level qualifiers (variant, matrices, battery, footnotes) are added to
   every chunk header on that page.
2. Page text is returned alongside the chunks, for parent-page retrieval.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .corpus import TITLES

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
FOOTNOTE_LINE = re.compile(r"^\*\s?[A-Z][^\n]{2,60}$", re.M)


def page_annotations(fname: str, text: str, file_has_custom: bool) -> list[str]:
    """Page-level qualifiers that otherwise live in one chunk only (v1 failures Q4 and Q7)."""
    notes = []
    if "Tech_Tiers" in fname:  # technical data sheets
        m = re.search(r"Matrices:\s*([^\n]+)", text)
        if m:
            if file_has_custom:  # only label variants in sheets that have a Custom Cased page
                custom = "CUSTOM" in text and "CASED" in text
                notes.append("variant: Custom Cased" if custom else "variant: standard (not Custom Cased)")
            notes.append(f"Matrices: {m.group(1).strip()}")
        b = re.search(r"Battery(?: Size)?:\s*([^\n]+)", text)
        if b:
            notes.append(re.sub(r"\s+", " ", b.group(0)).strip())
    footnotes = [f.strip() for f in FOOTNOTE_LINE.findall(text)][:2]
    if footnotes:
        notes.append("footnotes: " + "; ".join(footnotes))
    return notes


def load_chunks(docs_dir: Path, chunk_size: int, overlap: int, prefix: bool, variant_headers: bool
                ) -> tuple[list[Document], dict[tuple[str, int], str]]:
    pdfs = sorted(Path(docs_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {docs_dir}.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks, pages = [], {}
    for pdf in pdfs:
        title = TITLES.get(pdf.name, pdf.stem.replace("_", " "))
        loaded = PyMuPDFLoader(str(pdf)).load()
        has_custom = any("CUSTOM" in p.page_content and "CASED" in p.page_content for p in loaded)
        for page in loaded:
            text = CONTROL_CHARS.sub(" ", page.page_content).strip()  # PDFs contain stray control bytes
            if not text:
                continue
            pno = int(page.metadata.get("page", 0)) + 1  # loader is 0-indexed
            notes = page_annotations(pdf.name, text, has_custom) if variant_headers else []
            header = "[" + " | ".join([f"Document: {title}", f"page {pno}"] + notes) + "]"
            meta = {"file": pdf.name, "page": pno, "title": title}
            pages[(pdf.name, pno)] = f"{header}\n{text}" if prefix else text
            for i, piece in enumerate(splitter.split_text(text)):
                content = f"{header}\n{piece}" if prefix else piece
                chunks.append(Document(page_content=content, metadata={**meta, "chunk": i}))
    return chunks, pages


def get_embeddings(name: str):
    from langchain_huggingface import HuggingFaceEmbeddings
    query_kwargs = {"normalize_embeddings": True}
    if "bge" in name.lower() and "-en" in name.lower():
        query_kwargs["prompt"] = "Represent this sentence for searching relevant passages: "
    return HuggingFaceEmbeddings(model_name=name, encode_kwargs={"normalize_embeddings": True},
                                 query_encode_kwargs=query_kwargs)


def get_vectorstore(chunks, embeddings, emb_name, docs_dir, index_dir, chunk_size, overlap, prefix,
                    variant_headers, verbose=True) -> Chroma:
    files_sig = ",".join(f"{p.name}:{p.stat().st_size}" for p in sorted(Path(docs_dir).glob("*.pdf")))
    key = f"{emb_name}|{chunk_size}|{overlap}|{prefix}|{variant_headers}|{files_sig}"
    cfg_id = hashlib.md5(key.encode()).hexdigest()[:10]
    vs = Chroma(collection_name="omega", embedding_function=embeddings,
                persist_directory=os.path.join(index_dir, cfg_id))
    if not vs.get(limit=1)["ids"]:
        if verbose:
            print(f"  Embedding {len(chunks)} chunks into {index_dir}/{cfg_id} ...")
        ids = [f"{c.metadata['file']}|{c.metadata['page']}|{c.metadata['chunk']}" for c in chunks]
        for i in range(0, len(chunks), 64):
            vs.add_documents(chunks[i:i + 64], ids=ids[i:i + 64])
    elif verbose:
        print(f"  Reusing existing index {index_dir}/{cfg_id}")
    return vs
