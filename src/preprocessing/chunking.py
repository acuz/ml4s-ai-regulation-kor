import json
from datetime import datetime
from hashlib import sha256
from itertools import groupby
from string import ascii_lowercase


def _heading_kind(line):
    words = line.lower().split()
    if len(words) != 2:
        return None

    kind, number = words
    if kind == "article":
        if number[-1] in ascii_lowercase:
            number = number[:-1]
        if number.isdecimal():
            return kind
    elif kind in ("chapter", "section", "title", "part", "annex"):
        if number.isdecimal() or all(letter in "ivxlcdm" for letter in number):
            return kind
    return None


def _is_journal_header(line):
    line = " ".join(line.split()).removeprefix("EN ").removesuffix(" EN")
    prefix = "OJ L, "
    if not line.startswith(prefix):
        return False
    try:
        datetime.strptime(line.removeprefix(prefix), "%d.%m.%Y")
    except ValueError:
        return False
    return True


def _is_journal_footer(line):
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
    return (
        page.isdecimal()
        and total.isdecimal()
        and address.startswith(
            ("http://data.europa.eu/eli/", "https://data.europa.eu/eli/")
        )
    )


def _paragraphs(lines):
    paragraph = []
    for line in lines:
        if line.strip():
            paragraph.append(line)
        elif paragraph:
            yield paragraph
            paragraph = []
    if paragraph:
        yield paragraph


def _pdf_units(blocks):
    """Keep detected articles together across pages, otherwise use paragraphs."""
    article = []
    article_heading = None
    first_page = None
    in_annex = False

    for block in blocks:
        page = block.get("page")
        lines = block["text"].strip().splitlines()

        if lines and _is_journal_header(lines[0]):
            lines = lines[1:]
        if lines and _is_journal_footer(lines[-1]):
            lines = lines[:-1]

        for paragraph in _paragraphs(lines):
            heading = paragraph[0].strip()
            kind = _heading_kind(heading)
            if kind == "annex":
                in_annex = True
            starts_article = kind == "article" and not in_annex
            starts_division = kind is not None and kind != "article"

            if (
                starts_article
                or starts_division
                or heading.startswith("Done at Brussels,")
            ):
                if article:
                    yield "\n\n".join(article), first_page, article_heading
                    article = []
                article_heading = None
            if starts_article:
                article_heading = heading
                first_page = page

            text = " ".join(paragraph)
            text = " ".join(text.split())
            if article_heading:
                article.append(text)
            else:
                yield text, page, block.get("section")

    if article:
        yield "\n\n".join(article), first_page, article_heading


def _text_units(blocks):
    """Choose PDF articles, HTML sections, or individual blocks."""
    if any(block.get("page") is not None for block in blocks):
        yield from _pdf_units(blocks)
        return

    for section, group in groupby(blocks, key=lambda block: block.get("section")):
        texts = [block["text"].strip() for block in group if block["text"].strip()]
        if section and texts:
            yield "\n\n".join(texts), None, section
        else:
            for text in texts:
                yield text, None, None


def chunk_document(document):
    """Make one chunk per structural unit with stable IDs and source metadata."""
    source = document["source"]
    doc_id = sha256(source.encode("utf-8")).hexdigest()
    chunks = []

    for index, (text, page, section) in enumerate(_text_units(document["blocks"])):
        hash_input = json.dumps([doc_id, index, text], ensure_ascii=False)
        chunks.append(
            {
                "doc_id": doc_id,
                "chunk_id": sha256(hash_input.encode("utf-8")).hexdigest(),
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
