from typing import Dict, Any, List
from .llm import llm_json

SUMMARY_SCHEMA = """{
  \"summary\": "string",
  \"key_points\": ["string", "string", "string", "string", "string"]
}"""

def summarize_paper(title: str, abstract: str, retrieved_context: str = "") -> Dict[str, Any]:
    system = "You are an academic writing assistant. Write concise, factual summaries."
    user = f"""Summarize this paper for a literature review.

Title: {title}

Abstract: {abstract}

(If available) Retrieved evidence context (RAG):
{retrieved_context}

Requirements:
- 1 short paragraph summary (academic tone)
- 4–6 key points (bullets) with minimal fluff
- Do NOT invent results not supported by abstract/context
"""
    return llm_json(system, user, SUMMARY_SCHEMA, max_tokens=850)
