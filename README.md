# APRA Demo (OpenAI + Multimedia: Figures + Figure-aware Synthesis)

This is a demo-ready build of an **Autonomous Personal Research Assistant (APRA)** with **full embedding-based RAG**:
- Searches papers (arXiv)
- Downloads PDFs
- Extracts embedded figures from PDFs (multimedia)
- Generates per-paper summaries (LLM)
- Produces a cross-paper mini-review with a **Notable Figures** section (LLM)
- Streamlit UI with a **Figure Gallery**
- FastAPI backend serving results and static images

## 1) Setup

### Create env + install
```bash
conda create -n apra python=3.10 -y
conda activate apra
pip install -r requirements.txt
```

### Add your API key
Create a `.env` file in the repo root:
```bash
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

## 2) Run

### Terminal 1 (backend)
```bash
uvicorn backend.main:app --reload --port 8000
```

### Terminal 2 (frontend)
```bash
streamlit run frontend/app.py
```

Open the Streamlit URL shown in terminal (usually http://localhost:8501).

## 3) Demo Script (2–3 minutes)

1. Enter a topic: `retrieval augmented generation for literature review automation`
2. Click **Run Research**
3. Show:
   - Paper list (left)
   - Per-paper summaries tab
   - Mini-review tab (mentions themes + gaps)
   - Figure Gallery tab (images extracted from PDFs)
4. Mention multimedia angle:
   - "We extract PDF figures and generate figure-context notes; synthesis includes notable figures."

## 4) Notes
- This demo focuses on arXiv for reliability (no extra API keys).
- Figure captions are inferred from page text context (LLM), not a vision model.


## 5) RAG Details
- Per-paper RAG: we build a FAISS index from each paper's abstract + extracted PDF page text and retrieve top evidence chunks before summarization.
- Global RAG: we build a FAISS index across all retrieved papers and retrieve evidence chunks before synthesis.
- Embeddings model: `text-embedding-3-small` (configurable via `OPENAI_EMBED_MODEL`).


## 6) Evidence View (for marking/demo)
In the Streamlit sidebar, enable **Show RAG evidence** to display the retrieved evidence chunks used for:
- each paper summary (per-paper RAG)
- the mini-review synthesis (global RAG)


 ### Contributers:
[Promita](https://github.com/promita1) , 
[Harshita Ajmani](https://github.com/HarshitaAjmani) , 
[Ashee Mishra]
