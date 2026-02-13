from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import faiss

from .llm import embed_texts

@dataclass
class Chunk:
    text: str
    meta: Dict[str, Any]

class RAGStore:
    """Simple FAISS (IP) store with OpenAI embeddings.
    - Uses cosine similarity via normalized vectors + inner product index.
    - Keeps metadata aligned with vectors by position.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: List[Chunk] = []
        self._xb: Optional[np.ndarray] = None

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
        # Simple whitespace chunker (robust for demo)
        words = text.split()
        if not words:
            return []
        chunks = []
        i = 0
        while i < len(words):
            chunk_words = words[i:i+chunk_size]
            chunks.append(" ".join(chunk_words))
            if i + chunk_size >= len(words):
                break
            i = max(0, i + chunk_size - overlap)
        return chunks

    def add_texts(self, texts: List[str], metas: List[Dict[str, Any]], batch: int = 64) -> None:
        all_chunks: List[str] = []
        all_metas: List[Dict[str, Any]] = []

        for t, m in zip(texts, metas):
            for c in self.chunk_text(t):
                all_chunks.append(c)
                all_metas.append(m)

        if not all_chunks:
            return

        vecs = []
        for start in range(0, len(all_chunks), batch):
            vecs.append(embed_texts(all_chunks[start:start+batch]))
        x = np.vstack(vecs).astype("float32")
        # Normalize for cosine similarity
        faiss.normalize_L2(x)

        self.index.add(x)
        for c, m in zip(all_chunks, all_metas):
            self.chunks.append(Chunk(text=c, meta=m))

    def search(self, query: str, k: int = 6) -> List[Chunk]:
        if self.index.ntotal == 0:
            return []
        qv = embed_texts([query]).astype("float32")
        faiss.normalize_L2(qv)
        D, I = self.index.search(qv, k)
        hits: List[Chunk] = []
        for idx in I[0]:
            if idx < 0 or idx >= len(self.chunks):
                continue
            hits.append(self.chunks[idx])
        return hits

def build_paper_store(paper_id: str, title: str, abstract: str, page_context: Dict[int, str]) -> Optional[RAGStore]:
    # Build a per-paper RAG store (prevents cross-paper contamination during summarization)
    texts = [abstract]
    for _, t in sorted(page_context.items()):
        if t:
            texts.append(t)
    joined = "\n\n".join([t for t in texts if t])
    if not joined.strip():
        return None
    # Determine embedding dim by embedding once
    test = embed_texts([joined[:1000]])
    dim = int(test.shape[1])
    store = RAGStore(dim)
    store.add_texts([joined], metas=[{"paper_id": paper_id, "title": title}])
    return store

def build_global_store(papers: List[Dict[str, Any]]) -> Optional[RAGStore]:
    # Build a global store for topic-level synthesis retrieval
    texts = []
    metas = []
    for p in papers:
        paper = p.get("paper", {})
        pid = paper.get("paper_id")
        title = paper.get("title")
        abstract = paper.get("abstract", "")
        extra = p.get("rag_text", "")
        blob = "\n\n".join([abstract, extra]).strip()
        if not blob:
            continue
        texts.append(blob)
        metas.append({"paper_id": pid, "title": title})
    if not texts:
        return None
    test = embed_texts([texts[0][:1000]])
    dim = int(test.shape[1])
    store = RAGStore(dim)
    store.add_texts(texts, metas=metas)
    return store

def format_retrieved(chunks: List[Chunk], max_chars: int = 3500) -> str:
    out = []
    used = 0
    for ch in chunks:
        pid = ch.meta.get("paper_id", "unknown")
        title = ch.meta.get("title", "")
        block = f"[{pid}] {title}\n{ch.text}".strip()
        if used + len(block) > max_chars:
            break
        out.append(block)
        used += len(block)
    return "\n\n---\n\n".join(out)
