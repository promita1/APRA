import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Any, Tuple

def extract_page_text(doc: fitz.Document, page_i: int, max_chars: int = 2500) -> str:
    try:
        t = doc[page_i].get_text("text") or ""
        t = " ".join(t.split())
        return t[:max_chars]
    except Exception:
        return ""

def extract_figures(pdf_path: str, out_dir: str, max_images: int = 12) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """Extract embedded images. Returns:
    - figures: list[{page, file}]
    - page_context: map page_index -> extracted page text (for captioning)
    """
    out: List[Dict[str, Any]] = []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    page_context = {}

    count = 0
    stem = Path(pdf_path).stem

    for page_i in range(len(doc)):
        page = doc[page_i]
        images = page.get_images(full=True)

        if images:
            page_context[page_i] = extract_page_text(doc, page_i)

        for img_i, img in enumerate(images):
            if count >= max_images:
                doc.close()
                return out, page_context

            xref = img[0]
            base = doc.extract_image(xref)
            img_bytes = base.get("image", b"")
            ext = base.get("ext", "png")

            # Some PDFs include tiny icons/logos; still ok for demo
            fname = f"{stem}_p{page_i+1}_{img_i}.{ext}"
            fpath = out_path / fname
            try:
                fpath.write_bytes(img_bytes)
                out.append({"page": page_i + 1, "file": str(fpath)})
                count += 1
            except Exception:
                continue

    doc.close()
    return out, page_context
