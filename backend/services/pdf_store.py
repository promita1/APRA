import requests
from pathlib import Path

def download_pdf(pdf_url: str, out_path: str, timeout: int = 60) -> str:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # arXiv pdf urls are direct; still use streaming for safety
    with requests.get(pdf_url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    return str(out)
