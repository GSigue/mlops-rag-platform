"""Build the Chroma vector store from source PDFs.

Run once when you have the PDFs (handoff: "No persisted store -> rebuild"):

    python -m app.retrieval.ingest

Uses LlamaParse if ENABLE_LLAMAPARSE=true (better tables), otherwise falls back
to PyPDF. Semantic chunking if available, else recursive character splitting.
"""
from __future__ import annotations

import glob
import logging
import os
import sys
from typing import List

from langchain_core.documents import Document

from app.config import config
from app.retrieval.store import get_embeddings, get_vectorstore

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ingest")


def _load_pdfs(pdf_dir: str) -> List[Document]:
    paths = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    if not paths:
        log.error("No PDFs found in %s", pdf_dir)
        return []

    if config.enable_llamaparse and os.getenv("LLAMA_CLOUD_API_KEY"):
        from llama_parse import LlamaParse

        parser = LlamaParse(result_type="markdown")
        docs: List[Document] = []
        for p in paths:
            parsed = parser.load_data(p)
            for d in parsed:
                docs.append(Document(page_content=d.text, metadata={"source": os.path.basename(p)}))
        return docs

    from langchain_community.document_loaders import PyPDFLoader

    docs = []
    for p in paths:
        docs.extend(PyPDFLoader(p).load())
    return docs


def _split(docs: List[Document]) -> List[Document]:
    try:
        from langchain_experimental.text_splitter import SemanticChunker

        splitter = SemanticChunker(get_embeddings())
        return splitter.split_documents(docs)
    except Exception as e:  # noqa: BLE001
        log.warning("SemanticChunker unavailable (%s); using recursive splitter", e)
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
        )
        return splitter.split_documents(docs)


def main() -> int:
    docs = _load_pdfs(config.pdf_source_dir)
    if not docs:
        return 1
    chunks = _split(docs)
    log.info("Loaded %d docs -> %d chunks", len(docs), len(chunks))
    vs = get_vectorstore()
    vs.add_documents(chunks)
    log.info("Ingested into collection '%s' at %s", config.collection_name, config.chroma_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
