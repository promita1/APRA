import arxiv
from typing import List
from ..models.schemas import Paper

def search_arxiv(topic: str, max_results: int = 5) -> List[Paper]:
    # arXiv returns more stable metadata than scraping
    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    papers: List[Paper] = []
    for r in search.results():
        paper_id = r.get_short_id()
        year = r.published.year if getattr(r, "published", None) else None
        papers.append(Paper(
            paper_id=paper_id,
            title=r.title.strip().replace("\n", " "),
            authors=[a.name for a in (r.authors or [])],
            year=year,
            abstract=(r.summary or "").strip(),
            pdf_url=r.pdf_url,
            arxiv_url=getattr(r, "entry_id", None)
        ))
    return papers
