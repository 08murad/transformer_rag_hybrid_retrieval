import re
from pathlib import Path
from docx import Document as DocxDocument
from pypdf import PdfReader


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(
    path: Path,
    enable_ocr: bool = False,
    tess_cmd: str = "",
    ocr_lang: str = "ben+eng",
) -> list[dict]:
    reader = PdfReader(str(path))
    blocks = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = normalize_text(raw)

        if not cleaned and enable_ocr:
            try:
                import pytesseract
                from pdf2image import convert_from_path

                if tess_cmd:
                    pytesseract.pytesseract.tesseract_cmd = tess_cmd
                images = convert_from_path(
                    str(path), first_page=page_num, last_page=page_num, dpi=200
                )
                ocr_parts = [
                    pytesseract.image_to_string(img, lang=ocr_lang) for img in images
                ]
                cleaned = normalize_text("\n".join(ocr_parts))
            except Exception:
                cleaned = ""

        if cleaned:
            blocks.append({"text": cleaned, "page": page_num})

    return blocks


def extract_docx(path: Path) -> list[dict]:
    doc = DocxDocument(str(path))
    parts = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    combined = normalize_text("\n".join(parts))
    return [{"text": combined, "page": None}] if combined else []


def extract_document(
    path: Path,
    enable_ocr: bool = False,
    tess_cmd: str = "",
    ocr_lang: str = "ben+eng",
) -> tuple[list[dict], str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path, enable_ocr=enable_ocr, tess_cmd=tess_cmd, ocr_lang=ocr_lang), "pdf"
    if suffix == ".docx":
        return extract_docx(path), "docx"
    raise ValueError(f"Unsupported file format: {suffix}")


def chunk_blocks(
    blocks: list[dict],
    chunk_size: int = 1200,
    overlap: int = 200,
    min_chars: int = 40,
) -> list[dict]:
    chunks = []
    step = max(1, chunk_size - overlap)

    for block in blocks:
        text = block.get("text", "")
        page = block.get("page")
        length = len(text)
        if length < min_chars:
            continue

        start = 0
        while start < length:
            end = min(length, start + chunk_size)
            if end < length:
                split_at = max(
                    text.rfind("\n", start + step // 2, end),
                    text.rfind("।", start + step // 2, end),
                    text.rfind(". ", start + step // 2, end),
                    text.rfind(" ", start + step // 2, end),
                )
                if split_at > start:
                    end = split_at + 1

            piece = text[start:end].strip()
            if len(piece) >= min_chars:
                chunks.append({"text": piece, "page": page})

            if end >= length:
                break
            start = max(start + 1, end - overlap)

    return chunks