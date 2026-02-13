from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class AnalyzeRequest(BaseModel):
    topic: str = Field(..., min_length=3)
    max_papers: int = Field(5, ge=1, le=15)
    max_figures_per_paper: int = Field(10, ge=0, le=30)

class Paper(BaseModel):
    paper_id: str
    title: str
    authors: List[str]
    year: Optional[int] = None
    abstract: str
    pdf_url: str
    arxiv_url: Optional[str] = None

class FigureInfo(BaseModel):
    file: str              # local path
    url: str               # served URL from backend
    page: int
    caption: Optional[str] = None

class PaperAnalysis(BaseModel):
    paper: Paper
    summary: str
    key_points: List[str]
    figures: List[FigureInfo] = []
    rag_evidence: str = ""  # top retrieved chunks used for summarization

class AnalyzeResponse(BaseModel):
    topic: str
    papers: List[PaperAnalysis]
    mini_review: str
    notable_figures: List[Dict[str, Any]] = []
    synthesis_rag_evidence: str = ""  # retrieved chunks used for mini-review
