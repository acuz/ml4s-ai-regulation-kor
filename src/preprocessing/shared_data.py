import csv
from filecmp import cmp
from xml.etree import ElementTree

from bs4 import BeautifulSoup

from src.config import RAW_DATA_DIR
from src.preprocessing.extraction import (
    extract_html,
    extract_jsonl,
    extract_pdf,
    new_document,
)

# replace cellar to chunks language codes
EU_LANGUAGES = {
    "bul": "bg",
    "ces": "cs",
    "dan": "da",
    "deu": "de",
    "ell": "el",
    "eng": "en",
    "est": "et",
    "fin": "fi",
    "fra": "fr",
    "gle": "ga",
    "hrv": "hr",
    "hun": "hu",
    "ita": "it",
    "lav": "lv",
    "lit": "lt",
    "mlt": "mt",
    "nld": "nl",
    "pol": "pl",
    "por": "pt",
    "ron": "ro",
    "slk": "sk",
    "slv": "sl",
    "spa": "es",
    "swe": "sv",
}


ENGLISH_POLICY_COPIES = {
    "ai_act_2024_1689_eng.xhtml": "eu_ai_act_2024_1689_en.pdf",
    "ai_act_consolidated_20260727_eng.xhtml": "eu_ai_act_consolidated_20260727_en.pdf",
    "ai_act_proposal_com2021_206_eng_act.xhtml": "eu_ai_act_proposal_com2021_206_en.pdf",
    "ai_act_proposal_com2021_206_eng_annexes.xhtml": "eu_ai_act_proposal_com2021_206_annexes_en.pdf",
    "digital_omnibus_ai_2026_1744_eng.xhtml": "eu_digital_omnibus_ai_2026_1744_en.pdf",
}

EU_UNIT_LABELS = {"art": "Article", "rct": "Recital", "anx": "Annex"}
CHINESE_NUMERALS = "一二三四五六七八九十百零"

KOREAN_RUNNING_TITLE = "인공지능 발전과 신뢰 기반 조성 등에 관한 기본법"
ITALIAN_GAZETTE_HEADER = "GAZZETTA UFFICIALE DELLA REPUBBLICA ITALIANA"
TEXAS_RUNNING_HEADER = "H.B.ANo.A149"


def read_national_languages(folder):
    """Map each file listed in national_laws/manifest.csv to its language code."""
    manifest = folder / "manifest.csv"

    if not manifest.is_file():
        return {}

    with manifest.open(encoding="utf-8-sig", newline="") as file:
        return {
            row["file"]: row["language"] for row in csv.DictReader(file) if row["file"]
        }


def add_block(blocks, text, section=None, page=None):
    """Append a block to the list unless its text is blank."""
    if text.strip():
        blocks.append({"text": text.strip(), "section": section, "page": page})


def html_text(tag):
    """All text inside a tag on one line, with single spaces."""

    return " ".join(tag.get_text(" ", strip=True).split())


def extract_proposal(soup, doc):
    """Read the 2021 proposal, which was converted from Word and has no unit IDs."""
    section = None
    recital_number = 0

    for tag in soup.select("p, table"):
        if tag.find_parent(["table", "dd"]):
            continue

        classes = tag.get("class", [])
        text = html_text(tag)

        if "ManualConsidrant" in classes:
            recital_number += 1
            add_block(doc["blocks"], text, f"Recital ({recital_number})")
            section = None
            continue
        if "Titrearticle" in classes or "Annexetitre" in classes:
            section = text
        elif "SectionTitle" in classes or "ManualHeading2" in classes:
            section = None

        add_block(doc["blocks"], text, section)


def split_omnibus_article(unit, section, doc):
    """Add one block per amendment point of a Digital Omnibus article."""
    heading_tags = unit.find_all(["p", "div"], recursive=False)
    heading = " ".join(html_text(tag) for tag in heading_tags)
    tables = unit.find_all("table", recursive=False)

    for point_number, table in enumerate(tables, start=1):
        add_block(
            doc["blocks"],
            f"{heading}\n\n{html_text(table)}",
            f"{section}, point ({point_number})",
        )

    return len(tables) > 0


def extract_eu_xhtml(path):
    """One block per article, recital or annex, using the IDs in the CELLAR markup."""
    stem = path.stem.removesuffix("_act").removesuffix("_annexes")
    language = EU_LANGUAGES.get(stem.rsplit("_", 1)[-1])
    doc = new_document(path, language)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")

    units = soup.select(
        "div.eli-subdivision[id^='art_'], div[id^='rct_'], div[id^='anx_']"
    )

    if not units:
        extract_proposal(soup, doc)
        return doc

    doc["blocks_are_chunks"] = True

    for unit in units:
        kind, number = unit["id"].split("_", 1)

        if "." in number:
            continue
        if kind == "rct":
            number = f"({number})"

        section = f"{EU_UNIT_LABELS[kind]} {number}"

        if path.stem.startswith("digital_omnibus_ai_") and kind == "art":
            if split_omnibus_article(unit, section, doc):
                continue

        add_block(doc["blocks"], html_text(unit), section)

    return doc


def extract_japan_xml(path):
    """One block per article of the Japanese e-Gov law XML."""
    law = ElementTree.parse(path).getroot()
    doc = new_document(path, law.get("Lang", "ja"))
    doc["blocks_are_chunks"] = True

    for part in law.findall("LawBody/*"):
        if part.tag == "MainProvision":
            label = "Article"
        elif part.tag == "SupplProvision":
            label = "Supplementary provision"
        else:
            continue

        articles = part.findall(".//Article")

        if not articles:
            add_block(doc["blocks"], "".join(part.itertext()), label)
        for article in articles:
            pieces = ["".join(child.itertext()).strip() for child in article]
            add_block(
                doc["blocks"], "\n\n".join(pieces), f"{label} {article.get('Num')}"
            )

    return doc


def chinese_article_heading(text):
    """Return '第一条' for a paragraph that starts with that article marker"""
    before, marker, _ = text.partition("条")
    number = before.removeprefix("第")

    if not marker or not before.startswith("第") or not number:
        return None
    if all(character in CHINESE_NUMERALS for character in number):
        return before + marker

    return None


def extract_china_html(path):
    """Label each paragraph of a CAC page with its article."""
    doc = new_document(path, "zh")
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    content = soup.find(id="BodyLabel")

    if content is None:
        return extract_html(path, language="zh")

    section = None

    for paragraph in content.find_all("p"):
        text = html_text(paragraph)
        heading = chinese_article_heading(text)
        if heading:
            section = heading
        add_block(doc["blocks"], text, section)

    return doc


def national_heading(line, language):
    """Return the article label if this PDF line starts an article."""
    if language == "ko" and line.startswith("제"):
        heading, bracket, _ = line.partition("(")
        number, marker, suffix = heading[1:].partition("조")
        inserted_article = suffix.removeprefix("의").isdecimal()
        if (
            bracket
            and marker
            and number.isdecimal()
            and (not suffix or inserted_article)
        ):
            return heading

    if line.startswith(("Article ", "Art. ")):
        label, _, rest = line.partition(" ")
        number = rest.split(maxsplit=1)[0].rstrip(".ºª") if rest.strip() else ""
        if number.isdecimal():
            return f"{label} {number}"

    if line.startswith("Sec.A"):
        return "Sec. " + line.removeprefix("Sec.A").partition(".AA")[0]
    if line.startswith("SECTIONA"):
        return "Section " + line.removeprefix("SECTIONA").partition(".AA")[0]

    return None


def clean_national_line(line, language, is_texas):
    """Return the text of one PDF line."""
    line = line.strip()
    if is_texas:
        first, _, rest = line.partition(" ")
        if first.isdecimal():
            line = rest.strip()
        if line == TEXAS_RUNNING_HEADER:
            return None

    if not line or line.isdecimal() or line.startswith("—"):
        return None
    if language == "ko" and line == KOREAN_RUNNING_TITLE:
        return None
    if language == "it" and ITALIAN_GAZETTE_HEADER in line:
        return None
    return line


def lines_with_pages(pages):
    """Yield (page, line) for every line of every page block."""
    for page_block in pages:
        for line in page_block["text"].splitlines():
            yield page_block["page"], line


def group_into_articles(pages, language, is_texas):
    """Turn PDF page blocks into one block per article, keeping the article's first page."""
    articles = []
    lines = []
    section = None
    first_page = None
    for page, raw_line in lines_with_pages(pages):
        if language == "it" and raw_line.strip() == "LAVORI PREPARATORI":
            break

        line = clean_national_line(raw_line, language, is_texas)

        if line is None:
            continue

        heading = national_heading(line, language)

        if heading:
            add_block(articles, " ".join(lines), section, first_page)
            lines = []
            section = heading
            first_page = page
        if first_page is None:
            first_page = page
        if is_texas:
            line = line.replace(".AA", ". ")

        lines.append(line)

    add_block(articles, " ".join(lines), section, first_page)

    return articles


def extract_italian_correction(path, language):
    """Keep only the correction notice to Law 132/2025 from its gazette issue."""
    doc = extract_pdf(path, language, pages=[23], sort=False)
    start = "Comunicato relativo alla legge 23 settembre 2025"

    for block in doc["blocks"]:
        _, marker, correction = block["text"].partition(start)

        if marker:
            block["text"] = marker + correction.partition("25A05735")[0]
            block["section"] = "Correction to Art. 26"

    doc["blocks_are_chunks"] = True

    return doc


def extract_national_pdf(path, language):
    """One block per article of a national law PDF."""
    if language == "it" and "rettifica" in path.name:
        return extract_italian_correction(path, language)
    if language == "it":
        doc = extract_pdf(path, language, pages=range(3, 14), sort=False)
    else:
        doc = extract_pdf(path, language)

    is_texas = path.parent.name == "us_texas"
    pages = doc["blocks"]
    articles = group_into_articles(pages, language, is_texas)

    if any(block["section"] for block in articles):
        doc["blocks"] = articles
        doc["blocks_are_chunks"] = True
    else:
        doc["blocks"] = pages

    return doc


def extract_shared(path, staging, national_languages):
    """Return the documents of one staged file."""
    folder = path.relative_to(staging).parts[0]
    suffix = path.suffix.lower()

    if folder == "scholarship" and suffix == ".jsonl":
        canonical = RAW_DATA_DIR / "scholarship" / path.name

        if canonical.is_file() and cmp(path, canonical, shallow=False):
            return []

        return extract_jsonl(path)

    if folder == "eu_ai_act" and suffix == ".xhtml":
        english_pdf = ENGLISH_POLICY_COPIES.get(path.name)

        if english_pdf and (RAW_DATA_DIR / "policy" / english_pdf).is_file():
            return []

        return [extract_eu_xhtml(path)]

    if folder == "national_laws":
        relative_path = path.relative_to(staging / "national_laws").as_posix()
        language = national_languages.get(relative_path)

        if suffix == ".pdf":
            return [extract_national_pdf(path, language)]
        if suffix == ".xml" and path.parent.name == "japan":
            return [extract_japan_xml(path)]

        if suffix in (".html", ".htm") and not path.with_suffix(".xml").is_file():
            if path.parent.name == "china":
                return [extract_china_html(path)]
            return [extract_html(path, language)]

    return []
