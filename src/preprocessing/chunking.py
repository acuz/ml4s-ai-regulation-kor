import json
from datetime import datetime
from hashlib import sha256
from itertools import groupby
from string import ascii_lowercase

COLUMNS = [
    "doc_id",
    "chunk_id",
    "chunk_index",
    "text",
    "source",
    "language",
    "document_type",
    "page",
    "section",
]

ROMAN_NUMERAL_LETTERS = "ivxlcdm"


def document_id(source):
    """SHA-256 of the UTF-8 string."""
    return sha256(source.encode("utf-8")).hexdigest()


def chunk_id(doc_id, chunk_index, text):
    """SHA-256 of the JSON list without ASCII."""
    payload = json.dumps([doc_id, chunk_index, text], ensure_ascii=False)

    return sha256(payload.encode("utf-8")).hexdigest()


# headings in PDF
def heading_kind(line):
    """Return type of a heading"""
    words = line.lower().split()

    if len(words) != 2:
        return None

    kind, number = words

    if kind == "article":
        if number[-1] in ascii_lowercase:  # for example Article 5a
            number = number[:-1]
        if number.isdecimal():
            return kind
    elif kind in ("chapter", "section", "title", "part", "annex"):
        is_roman = all(letter in ROMAN_NUMERAL_LETTERS for letter in number)
        if number.isdecimal() or is_roman:
            return kind

    return None


# headers, EN OJ L, 12.7.2024 for example
def is_journal_header(line):
    """True for the page header of the current official journal format.

    Applies to EU acts published since October 2023, precisely:
    -  AI Act (2024/1689),
    - the Digital Omnibus (2026/1744),
    - the Product Liability Directive (2024/2853).

    It is checked on every PDF page. Other PDFs never match. Older acts, like GDPR, DSA, use a different header, removed by is_old_journal_header()."""
    line = " ".join(line.split())
    line = line.removeprefix("EN ").removesuffix(" EN")
    prefix = "OJ L, "

    if not line.startswith(prefix):
        return False
    try:
        datetime.strptime(line.removeprefix(prefix), "%d.%m.%Y")
    except ValueError:
        return False

    return True


def is_journal_footer(line):
    """True for the page footer.

    Applies to same PDFs as is_journal_header: the AI Act, the Digital Omnibus and the Product Liability Directive."""
    words = line.split()

    if len(words) != 3:
        return False

    if words[0] == "ELI:":
        _, address, page_count = words
    elif words[1] == "ELI:":
        page_count, _, address = words
    else:
        return False

    page, _, total = page_count.partition("/")
    eli_prefixes = ("http://data.europa.eu/eli/", "https://data.europa.eu/eli/")

    return page.isdecimal() and total.isdecimal() and address.startswith(eli_prefixes)


def page_lines(page_text):
    """Lines of one PDF page without its official journal header and footer."""
    lines = page_text.strip().splitlines()
    if lines and is_journal_header(lines[0]):
        lines = lines[1:]
    if lines and is_journal_footer(lines[-1]):
        lines = lines[:-1]

    return lines


def paragraphs(lines):
    """Group lines into paragraphs."""
    paragraph = []
    for line in lines:
        if line.strip():
            paragraph.append(line)
        elif paragraph:
            yield paragraph
            paragraph = []
    if paragraph:
        yield paragraph


def is_recital_number(word):
    """True for a recital marker."""
    return word.startswith("(") and word.endswith(")") and word[1:-1].isdecimal()


def amendment_heading(line, current_section):
    """Return (heading, kind) for a paragraph of the Digital Omnibus PDF."""
    heading = line.strip()
    kind = heading_kind(heading)
    indent = len(line) - len(line.lstrip())

    if kind == "article" and indent < 30:
        return heading, None

    if not current_section or indent not in (7, 8):
        return heading, kind

    article = current_section.split(",", 1)[0]
    marker = heading.split()[0]

    if article in ("Article 1", "Article 2", "Article 3") and is_recital_number(marker):
        return f"{article}, point {marker}", "article"

    return heading, kind


def closes_unit(kind, lowered_heading):
    """True if this paragraph ends the article or recital being collected."""
    if kind not in (None, "article"):
        return True

    if lowered_heading.startswith(
        ("have adopted this regulation", "done at brussels,")
    ):
        return True  # the signature block

    return lowered_heading == "legislative financial statement"


def pdf_units(blocks, layout=None):
    """Yield (text, page, section) units from the page blocks of a PDF.

    layout:
    'original_ai_act' enables recital grouping,
    'amending_act' enables the Digital Omnibus amendment points.
    """
    unit_parts = []
    unit_section = None
    unit_page = None
    in_recitals = False
    in_annex = False
    in_financial_statement = False

    for block in blocks:
        page = block["page"]
        for paragraph in paragraphs(page_lines(block["text"])):
            if layout == "amending_act":
                heading, kind = amendment_heading(paragraph[0], unit_section)
            else:
                heading = paragraph[0].strip()
                kind = heading_kind(heading)
            lowered = heading.casefold()

            if lowered == "legislative financial statement":
                in_financial_statement = True
            elif kind:
                in_financial_statement = False
            if lowered == "whereas:" and layout == "original_ai_act":
                in_recitals = True
            if kind or lowered.startswith("have adopted this regulation"):
                in_recitals = False
            if kind == "annex":
                in_annex = True

            first_word = heading.split()[0]
            starts_recital = in_recitals and is_recital_number(first_word)
            starts_article = kind == "article" and not in_annex

            if starts_recital or starts_article or closes_unit(kind, lowered):
                if unit_parts:
                    yield "\n\n".join(unit_parts), unit_page, unit_section
                unit_parts = []
                unit_section = None

            if starts_recital:
                unit_section = f"Recital {first_word}"
                unit_page = page
            elif starts_article:
                unit_section = heading
                unit_page = page

            text = " ".join(" ".join(paragraph).split())
            if unit_section is None:
                label = (
                    "Legislative financial statement"
                    if in_financial_statement
                    else None
                )
                yield text, page, label
            elif unit_section.startswith("Recital ") and unit_parts:
                unit_parts[-1] += " " + text
            else:
                unit_parts.append(text)

    if unit_parts:
        yield "\n\n".join(unit_parts), unit_page, unit_section


def text_units(document):
    """Yield (text, page, section) units for a document that is not already chunked."""
    blocks = document["blocks"]

    if any(block.get("page") is not None for block in blocks):
        yield from pdf_units(blocks, document.get("pdf_layout"))

        for block in blocks:
            if block.get("footnotes"):
                yield block["footnotes"], block["page"], "Footnotes"

        return

    for section, group in groupby(blocks, key=lambda block: block.get("section")):
        texts = [block["text"].strip() for block in group if block["text"].strip()]

        if section and texts:
            yield "\n\n".join(texts), None, section
        else:
            for text in texts:
                yield text, None, None


def chunk_document(document):
    """Make one row per unit with stable IDs."""
    source = document["source"]
    doc_id = document_id(source)

    if document.get("blocks_are_chunks"):
        units = [
            (block["text"], block["page"], block["section"])
            for block in document["blocks"]
        ]
    else:
        units = text_units(document)

    chunks = []

    for index, (text, page, section) in enumerate(units):
        chunks.append(
            {
                "doc_id": doc_id,
                "chunk_id": chunk_id(doc_id, index, text),
                "chunk_index": index,
                "text": text,
                "source": source,
                "language": document.get("language"),
                "document_type": document["document_type"],
                "page": page,
                "section": section,
            }
        )

    return chunks
