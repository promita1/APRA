import os
from typing import List, Dict, Any
from openai import OpenAI

def get_client() -> OpenAI:
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def get_model() -> str:
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

def llm_text(system: str, user: str, max_tokens: int = 700) -> str:
    client = get_client()
    model = get_model()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.3,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()

def llm_json(system: str, user: str, schema_hint: str, max_tokens: int = 900) -> Dict[str, Any]:
    # Lightweight JSON mode via instruction (keeps demo simple & robust)
    txt = llm_text(
        system=system,
        user=user + "\n\nReturn STRICT JSON only that matches this schema:\n" + schema_hint,
        max_tokens=max_tokens,
    )
    # Best-effort parse
    import json, re
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def embed_texts(texts: List[str]):
    """Returns np.ndarray (n, d) float32 embeddings using OpenAI embeddings API."""
    import numpy as np
    client = get_client()
    model = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    # OpenAI API expects non-empty strings
    safe = [t if (isinstance(t, str) and t.strip()) else " " for t in texts]
    resp = client.embeddings.create(model=model, input=safe)
    vecs = [d.embedding for d in resp.data]
    return np.array(vecs, dtype="float32")
