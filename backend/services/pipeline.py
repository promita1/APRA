from typing import Dict, Any, List
from pathlib import Path
from .search import search_arxiv
from .pdf_store import download_pdf
from .pdf_media import extract_figures
from .summarize import summarize_paper
from .caption import caption_from_context
from .synthesize import synthesize_mini_review
from .rag_store import build_paper_store, build_global_store, format_retrieved

def run_pipeline(topic: str, max_papers: int, max_figures_per_paper: int, base_dir: str, static_base_url: str) -> Dict[str, Any]:
    base = Path(base_dir)
    papers_dir = base / "data" / "papers"
    figs_dir = base / "data" / "figures"
    papers_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    papers = search_arxiv(topic, max_results=max_papers)

    analyses: List[Dict[str, Any]] = []
    notable_figs: List[Dict[str, Any]] = []

    for p in papers:
        pdf_path = papers_dir / f"{p.paper_id}.pdf"
        try:
            download_pdf(p.pdf_url, str(pdf_path))
        except Exception:
            # Continue even if PDF fails (still can summarize abstract)
            pass

        # Extract figures + page context if PDF exists
        figures = []
        page_context = {}
        if pdf_path.exists() and max_figures_per_paper > 0:
            extracted, page_context = extract_figures(str(pdf_path), str(figs_dir), max_images=max_figures_per_paper)
            for f in extracted:
                local_file = f["file"]
                rel = str(Path(local_file).relative_to(base))
                url = f"{static_base_url}/{rel}"
                figures.append({"page": f["page"], "file": local_file, "url": url, "caption": None})

        # Build a compact text blob from pages with images (used for global RAG store too)
        ctx = ""
        if page_context:
            pages = sorted(page_context.keys())[:3]
            ctx = "\n\n".join([f"Page {i+1}: {page_context[i]}" for i in pages if page_context.get(i)])

        # Build per-paper RAG store and retrieve evidence for summarization
        rag_store = None
        try:
            rag_store = build_paper_store(p.paper_id, p.title, p.abstract, page_context)
        except Exception:
            rag_store = None

        retrieved_ctx = ""
        if rag_store is not None:
            hits = rag_store.search(f"Summarize the paper '{p.title}'. Focus on problem, method, findings, limitations.", k=6)
            retrieved_ctx = format_retrieved(hits, max_chars=3200)

        summ = summarize_paper(p.title, p.abstract, retrieved_ctx)
        summary = summ.get("summary", "").strip() or "(No summary generated)"
        key_points = [kp.strip() for kp in (summ.get("key_points") or []) if isinstance(kp, str) and kp.strip()]

        # Caption a small subset of figures (best pages)
        for fig in figures[:min(4, len(figures))]:
            page_i = fig["page"] - 1
            page_text = page_context.get(page_i, "")
            if page_text:
                try:
                    fig["caption"] = caption_from_context(p.title, page_text)
                except Exception:
                    fig["caption"] = None

            notable_figs.append({
                "paper_id": p.paper_id,
                "title": p.title,
                "page": fig["page"],
                "url": fig["url"],
                "caption": fig.get("caption")
            })

        analyses.append({
            "paper": p.model_dump(),
            "summary": summary,
            "key_points": key_points[:6],
            "figures": figures,
            "rag_evidence": retrieved_ctx,
            "rag_text": "\n\n".join([p.abstract, ctx]).strip() if 'ctx' in locals() else p.abstract
        })

    # Global RAG store for topic-level synthesis
    global_store = None
    try:
        global_store = build_global_store(analyses)
    except Exception:
        global_store = None

    retrieved_evidence = ""
    if global_store is not None:
        hits = global_store.search(f"{topic}. Provide key evidence and comparisons across the retrieved papers.", k=10)
        retrieved_evidence = format_retrieved(hits, max_chars=3500)

    mini_review = synthesize_mini_review(topic, analyses, notable_figs, retrieved_evidence)

    return {
        "topic": topic,
        "papers": analyses,
        "mini_review": mini_review,
        "notable_figures": notable_figs[:15],
        "synthesis_rag_evidence": retrieved_evidence
    }
