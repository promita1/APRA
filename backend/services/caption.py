from .llm import llm_text

def caption_from_context(paper_title: str, page_text: str) -> str:
    system = "You write short figure captions based on local paper text context."
    user = f"""Paper title: {paper_title}

Nearby page text:
{page_text}

Task:
Write a plausible, cautious caption describing what a figure on this page likely shows.
Rules:
- Keep it 1–2 sentences.
- Use hedging words like "likely" or "appears to" if uncertain.
- No hallucinated numeric results.
"""
    return llm_text(system, user, max_tokens=120)
