from datetime import datetime

MIN_WORDS = 10
MIN_CJK_CHARACTERS = 20
CJK_LANGUAGES = ("ja", "zh")

OLD_JOURNAL_FORMAT_SOURCES = {
    "data/raw/policy/eu_gdpr_2016_679_en.pdf",
    "data/raw/policy/eu_dsa_2022_2065_en.pdf",
}

SAFETY_REPORT_2025 = "data/raw/policy/intl_ai_safety_report_2025.pdf"

SAFETY_REPORT_HEADERS = {
    "Capabilities of general-purpose AI 1.1 How general-purpose AI is developed",
    "Risks 2.4 Impact of open-weight general-purpose AI models on AI risks",
    "Technical approaches to risk management 3.2 General challenges for risk management and policymaking",
    "Technical approaches to risk management 3.3 Risk identification and assessment",
    "Technical approaches to risk management 3.4 Risk mitigation and monitoring",
}


def normalise_languages(chunks):
    """Normalize 'en'."""
    chunks["language"] = chunks["language"].replace({"EN": "en"})

    return chunks


def is_long_enough(text, language, document_type):
    """At least 10 space separated words, or 20 unseparated characters for ja/zh legal text."""
    words = text.split()

    if len(words) >= MIN_WORDS:
        return True
    if language in CJK_LANGUAGES and document_type == "legal_text":
        return len("".join(words)) >= MIN_CJK_CHARACTERS

    return False


def drop_short_chunks(chunks):
    keep = [
        is_long_enough(text, language, document_type)
        for text, language, document_type in zip(
            chunks["text"], chunks["language"], chunks["document_type"]
        )
    ]
    print(f"Removed {len(keep) - sum(keep)} chunks below the length minimum")
    return chunks.loc[keep]


def is_old_journal_header(text):
    """True for an official journal header in the pre-2023 format, on odd or even pages."""
    left, label, right = text.partition("Official Journal of the European Union")

    if not label:
        return False

    before, after = left.split(), right.split()

    if len(before) == 3 and len(after) == 1:
        edition, page_ref, language = before
        date = after[0]
    elif len(before) == 2 and len(after) == 2:
        date, language = before
        edition, page_ref = after
    else:
        return False

    issue, _, page = page_ref.partition("/")

    if edition != "L" or language != "EN":
        return False
    if not issue.isdecimal() or not page.isdecimal():
        return False
    try:
        datetime.strptime(date, "%d.%m.%Y")
    except ValueError:
        return False

    return True


def drop_page_headers(chunks):
    """Remove running page headers that became chunks of their own."""
    journal_headers = chunks["source"].isin(OLD_JOURNAL_FORMAT_SOURCES) & chunks[
        "text"
    ].map(is_old_journal_header)

    first_on_page = ~chunks.duplicated(["source", "page"])
    report_headers = (
        chunks["source"].eq(SAFETY_REPORT_2025)
        & chunks["page"].notna()
        & first_on_page
        & chunks["text"].isin(SAFETY_REPORT_HEADERS)
    )

    print(f"Removed {journal_headers.sum()} Official Journal headers")
    print(f"Removed {report_headers.sum()} safety report headers")

    return chunks.loc[~(journal_headers | report_headers)]
