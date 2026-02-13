from typing import List, Dict, Any
from .llm import llm_text

def synthesize_mini_review(topic: str, per_paper: List[Dict[str, Any]], notable_figures: List[Dict[str, Any]], retrieved_evidence: str = "") -> str:
    system = "You are a research assistant generating a mini literature review with citations."
    # Build a compact input
    blocks = []
    for p in per_paper:
        pid = p.get("paper_id")
        title = p.get("title")
        summary = p.get("summary")
        kps = p.get("key_points", [])
        blocks.append(f"[{pid}] {title}\nSummary: {summary}\nKey points: " + "; ".join(kps[:6]))
    fig_block = "\n".join([f"[{f['paper_id']}] page {f['page']}: {f.get('caption','') or 'figure extracted'}" for f in notable_figures[:12]])

    user = f"""Topic: {topic}

You have these papers (use [paper_id] as citations):
{chr(10).join(blocks)}

Notable figure notes (optional support):
{fig_block}

You also have retrieved evidence chunks (RAG) below.

RAG evidence:
{retrieved_evidence}

Write a mini literature review with:
1) Overview (what the area is about)
2) Themes / approaches (group papers)
3) Limitations & gaps
4) Practical takeaways for building an autonomous literature review assistant
5) A short 'Notable figures' paragraph referencing extracted figures when helpful

Rules:
- Keep it ~400–700 words.
- Add citations like [paper_id] at the end of key claims.
- Don't fabricate results.
"""
    return llm_text(system, user, max_tokens=900)
