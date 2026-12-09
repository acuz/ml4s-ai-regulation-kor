import json
from pathlib import Path
from urllib.parse import quote
from src.config import RAW_DATA_DIR
import pymupdf
from bs4 import BeautifulSoup

DOCUMENT_TYPES = {
    "conferences": "scientific_paper",
    "scholarship": "scientific_paper",
    "policy": "policy_document",
    "national_laws": "legal_text",
}


def _make_document(path, language=None):
    folder = path.resolve().relative_to(RAW_DATA_DIR).parts[0]

    if folder not in DOCUMENT_TYPES:
        raise ValueError(f"Unknown source directory {folder!r} for {path}")

    source = path.as_posix().replace("%", "%25").replace("#", "%23")

    return {
        "source": source,
        "language": language,
        "document_type": DOCUMENT_TYPES[folder],
        "blocks": [],
    }


def extract_pdf(path, language=None):
    path = Path(path)
    doc = _make_document(path, language)

    with pymupdf.open(path) as pdf:
        if language is None:
            kind, value = pdf.xref_get_key(pdf.pdf_catalog(), "Lang")
            if kind == "string" and value.strip():
                doc["language"] = value.strip()
        for num, page in enumerate(pdf, start=1):
            text = page.get_text(sort=True).strip()
            if text:
                doc["blocks"].append({"text": text, "page": num, "section": None})

    return doc


def extract_html(path, language=None):
    path = Path(path)
    doc = _make_document(path, language)

    soup = BeautifulSoup(
        path.read_text(encoding="utf-8", errors="replace"), "html.parser"
    )
    if language is None and soup.html:
        doc["language"] = soup.html.get("lang") or soup.html.get("xml:lang") or None

    content = (
        soup.select_one(".govspeak") or soup.article or soup.main or soup.body or soup
    )
    for tag in content.select("nav, footer, script, style"):
        tag.decompose()

    current_section = None
    for tag in content.select("h1, h2, h3, h4, h5, h6, p, li"):
        text = " ".join(tag.get_text().split())
        if not text:
            continue
        if tag.name.startswith("h"):
            current_section = text
        doc["blocks"].append({"text": text, "page": None, "section": current_section})

    if not doc["blocks"]:
        raw_text = content.get_text()
        if raw_text.strip():
            doc["blocks"].append({"text": raw_text, "page": None, "section": None})

    return doc


def extract_jsonl(path):
    path = Path(path)
    base_doc = _make_document(path)
    docs = []
    seen_ids = set()

    with path.open(encoding="utf-8") as file:
        for line_num, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            abstract = record.get("abstract")
            if not isinstance(abstract, str) or not abstract.strip():
                continue

            raw_id = record.get("id")
            record_id = quote(str(raw_id), safe=":/") if raw_id is not None else ""
            if not record_id or record_id in seen_ids:
                record_id = f"line={line_num}"
            seen_ids.add(record_id)

            doc = base_doc.copy()
            doc["source"] += f"#{record_id}"
            doc["language"] = record.get("language") or None
            doc["blocks"] = [
                {"text": abstract.strip(), "page": None, "section": "Abstract"}
            ]
            docs.append(doc)

    return docs
