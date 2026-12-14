import json
from pathlib import Path
from urllib.parse import quote

import pymupdf
from bs4 import BeautifulSoup

from src.config import PROJECT_ROOT, RAW_DATA_DIR

DOCUMENT_TYPES = {
    "conferences": "scientific_paper",
    "scholarship": "scientific_paper",
    "policy": "policy_document",
    "eu_ai_act": "legal_text",
    "national_laws": "legal_text",
}

# two documents with specific rules in chunking
ORIGINAL_AI_ACT_PDF = "eu_ai_act_2024_1689_en.pdf"
DIGITAL_OMNIBUS_PDF = "eu_digital_omnibus_ai_2026_1744_en.pdf"


def source_path(path):
    """Return the path relative to project."""
    source = Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    source = source.replace("%", "%25")
    source = source.replace("#", "%23")

    return source


def document_type(path):
    """Look up the document type of a file in the raw data folder"""
    parts = Path(path).resolve().relative_to(RAW_DATA_DIR).parts
    folder = parts[0]

    if folder == "shared_data_staging" and len(parts) > 2:
        folder = parts[1]
    if folder not in DOCUMENT_TYPES:
        raise ValueError(f"Unknown source directory {folder!r} for {path}")

    return DOCUMENT_TYPES[folder]


def new_document(path, language=None):
    """Start an empty document for a file in the raw data folder"""
    return {
        "source": source_path(path),
        "language": language,
        "document_type": document_type(path),
        "blocks": [],
    }


def pdf_language(pdf):
    """Return the language declared in the PDF"""
    kind, value = pdf.xref_get_key(pdf.pdf_catalog(), "Lang")

    if kind == "string" and value.strip():
        return value.strip()

    return None


def starts_with_footnote_number(layout_block):
    """True if a text block starts with superscript number in brackets."""
    spans = layout_block["lines"][0]["spans"]

    if len(spans) < 3:
        return False

    return (
        spans[0]["text"].strip() == "("
        and spans[1]["text"].strip().isdecimal()
        and bool(spans[1]["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT)
        and spans[2]["text"].lstrip().startswith(")")
    )


def split_body_and_footnotes(page):
    """Return (body_text, footnote_text) for one page of the original document."""
    layout = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    footnote_boxes = []

    for layout_block in layout["blocks"]:
        if starts_with_footnote_number(layout_block):
            footnote_boxes.append(pymupdf.Rect(layout_block["bbox"]))

    if not footnote_boxes:
        return page.get_text(sort=True).strip(), ""

    body_box = pymupdf.Rect(page.rect)
    body_box.y1 = min(box.y0 for box in footnote_boxes)
    body = page.get_text(sort=True, clip=body_box).strip()
    footnotes = [page.get_text(sort=True, clip=box).strip() for box in footnote_boxes]

    return body, "\n\n".join(footnotes)


def extract_pdf(path, language=None, pages=None, sort=True):
    """Read a PDF into one block per non-empty page.

    Parameters:
    pages: optional collection of page numbers to keep.
    sort:
    True orders text by its position on the page,
    False keeps the order stored in the file.
    """
    path = Path(path)
    doc = new_document(path, language)

    if path.name == ORIGINAL_AI_ACT_PDF:
        doc["pdf_layout"] = "original_ai_act"
    elif path.name == DIGITAL_OMNIBUS_PDF:
        doc["pdf_layout"] = "amending_act"

    with pymupdf.open(path) as pdf:
        if language is None:
            doc["language"] = pdf_language(pdf)

        for page_number, page in enumerate(pdf, start=1):
            if pages is not None and page_number not in pages:
                continue

            footnotes = ""

            if path.name == ORIGINAL_AI_ACT_PDF:
                text, footnotes = split_body_and_footnotes(page)
            else:
                text = page.get_text(sort=sort).strip()

            if text or footnotes:
                block = {"text": text, "page": page_number, "section": None}

                if footnotes:
                    block["footnotes"] = footnotes
                doc["blocks"].append(block)

    return doc


def main_content(soup):
    """Choose the part of an HTML page that holds the text."""
    return (
        soup.select_one(".govspeak") or soup.article or soup.main or soup.body or soup
    )


def list_text(list_tag):
    """Text of a ul or ol HTML tags, one line per the highest list item."""
    items = list_tag.find_all("li", recursive=False)
    lines = [item.get_text(" ", strip=True) for item in items]

    return "\n".join(lines).strip()


def introduces_this_list(list_tag, previous_block):
    """True if the list follows a paragraph ending with ':' that is the previous block."""
    lead = list_tag.find_previous_sibling()

    if previous_block is None or lead is None or lead.name != "p":
        return False

    lead_text = " ".join(lead.get_text().split())

    return lead_text.endswith(":") and previous_block["text"] == lead_text


def extract_html(path, language=None):
    """Read headings, paragraphs and lists."""
    path = Path(path)
    doc = new_document(path, language)

    html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    if language is None and soup.html:
        doc["language"] = soup.html.get("lang") or soup.html.get("xml:lang") or None

    content = main_content(soup)

    for tag in content.select("nav, footer, script, style"):
        tag.decompose()

    current_section = None

    for tag in content.select("h1, h2, h3, h4, h5, h6, p, ul, ol, li"):
        if tag.find_parent(["ul", "ol"]):
            continue

        if tag.name in ("ul", "ol"):
            text = list_text(tag)

            if not text:
                continue

            previous_block = doc["blocks"][-1] if doc["blocks"] else None

            if introduces_this_list(tag, previous_block):
                previous_block["text"] += "\n" + text
                continue
        else:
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


def record_identifier(record, line_number, used_identifiers):
    """Choose the # sign suffix that identifies one JSONL record inside its file."""
    raw_id = record.get("id")

    if raw_id is None or raw_id == "":
        raw_id = record.get("openalex_id")

    identifier = ""

    if raw_id is not None:
        identifier = quote(str(raw_id), safe=":/")
    if not identifier or identifier in used_identifiers:
        identifier = f"line={line_number}"

    return identifier


def extract_jsonl(path):
    """Make one document per record with an abstract containing text."""
    path = Path(path)
    file_document = new_document(path)
    docs = []
    used_identifiers = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            abstract = record.get("abstract")

            if not isinstance(abstract, str) or not abstract.strip():
                continue

            identifier = record_identifier(record, line_number, used_identifiers)
            used_identifiers.add(identifier)

            doc = dict(file_document)
            doc["source"] = file_document["source"] + "#" + identifier
            doc["language"] = record.get("language") or None
            doc["blocks"] = [
                {"text": abstract.strip(), "page": None, "section": "Abstract"}
            ]
            docs.append(doc)

    return docs
