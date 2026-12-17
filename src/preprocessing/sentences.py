import pandas as pd

from src.preprocessing.chunking import COLUMNS, chunk_id

# Characters that end a sentence
# It covers Western marks, Chinese, Japanese, Arabic and Devanagari
# U+037E is Greek question mark
END_MARKS = ".!?…。！？؟।॥．\u037e"

# Quotes and brackets that can follow an end mark and still belong to the sentence
CLOSING_MARKS = "\"')]}»›”’」』】）》〕〉>"
OPENING_MARKS = "\"'([{«‹“‘「『【（〈《¿¡<"

# Short forms after which a period does not end a sentence
ABBREVIATIONS = {
    "art",
    "arts",
    "sec",
    "secs",
    "nos",
    "nr",
    "para",
    "paras",
    "par",
    "fig",
    "figs",
    "p",
    "pp",
    "cf",
    "e.g",
    "i.e",
    "vs",
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "abs",
    "bzw",
    "vgl",
    "ziff",
    "ust",
    "pkt",
    "lit",
    "poz",
    "dz",
    "np",
    "tj",
    "zob",
    "odst",
    "ods",
    "čl",
    "č",
    "písm",
    "str",
    "lett",
    "n",
    "núm",
}


def is_abbreviation(word, next_char):
    word = word.casefold()

    return word in ABBREVIATIONS or (word == "no" and next_char.isdecimal())


def is_marker_alone_on_line(text_before, word):
    """A list marker standing alone at the start of a line."""
    line = text_before.rsplit("\n", 1)[-1].strip()

    if line.startswith("<") and ">" in line:
        line = line.partition(">")[2].strip()
    if line.lstrip(OPENING_MARKS) != word:
        return False

    return is_dotted_number(word) or is_single_letter(word)


def is_number_before_lowercase(word, next_char):
    """An ordinal written with a period"""
    return is_dotted_number(word) and next_char.islower()


def is_day_before_month(word, text, next_start):
    """A day number followed by a month name and a year"""
    if not (word.isdecimal() and len(word) <= 2):
        return False
    if not text[next_start : next_start + 1].isupper():
        return False

    following = text[next_start:].split(maxsplit=2)

    if len(following) < 2:
        return False

    month, year = following[0], following[1]
    year = year.rstrip(CLOSING_MARKS + ".;,")

    return month.isalpha() and len(year) == 4 and year.isdecimal()


def is_spaced_short_form_or_initial(word, text_before, text, next_start):
    """A single letter in short forms"""
    if not is_single_letter(word):
        return False

    next_char = text[next_start : next_start + 1]
    next_two = text[next_start : next_start + 2]
    words_before = text_before.rsplit(maxsplit=2)
    previous_word = words_before[-2] if len(words_before) > 1 else ""

    if next_char.isalpha() and next_two.endswith("."):
        return True
    if (
        len(previous_word) == 2
        and previous_word[0].isalpha()
        and previous_word[1] == "."
    ):
        return True

    return word.isupper() and next_char.isupper()


def is_mid_sentence_short_form(word, text_before, next_char):
    parts = word.split(".")
    initials = len(parts) > 1 and all(
        len(part) == 1 and part.isalpha() for part in parts
    )
    short_form = word.casefold() == "etc" or text_before.casefold().endswith(
        (" et al", " such as")
    )

    return (initials or short_form) and (next_char.islower() or next_char.isdecimal())


def is_dotted_number(word):
    return all(part.isdecimal() for part in word.split("."))


def is_single_letter(word):
    return len(word) == 1 and word.isalpha()


def period_continues_sentence(text, sentence_start, period, next_start):
    """True if the period at text[period] does not end the sentence."""
    text_before = text[sentence_start:period].strip()

    if not text_before:
        return False

    word = text_before.rsplit(maxsplit=1)[-1].lstrip(OPENING_MARKS)

    while next_start < len(text) and text[next_start] in OPENING_MARKS:
        next_start += 1

    next_char = text[next_start : next_start + 1]

    return (
        is_abbreviation(word, next_char)
        or is_marker_alone_on_line(text_before, word)
        or is_number_before_lowercase(word, next_char)
        or is_day_before_month(word, text, next_start)
        or is_spaced_short_form_or_initial(word, text_before, text, next_start)
        or is_mid_sentence_short_form(word, text_before, next_char)
    )


def bracketed_note_end(text, index):
    """Return the index after a note."""
    if text[index] != "<" or not text[index + 1 : index + 2].isalpha():
        return None

    close = text.find(">", index + 1)

    if close == -1 or "\n" in text[index:close]:
        return None

    return close + 1


def split_sentences(text):
    """Yield the sentences of text in order, without surrounding whitespace."""
    start = 0
    index = 0

    while index < len(text):
        after_note = bracketed_note_end(text, index)

        if after_note is not None:
            index = after_note
            continue

        mark = text[index]

        if mark not in END_MARKS:
            index += 1
            continue

        end = index + 1

        while end < len(text) and text[end] in END_MARKS:
            end += 1

        end_of_marks = end

        while end < len(text) and text[end] in CLOSING_MARKS:
            end += 1

        next_start = end

        while next_start < len(text) and text[next_start].isspace():
            next_start += 1

        if next_start < len(text):
            if mark in ".!?…" and next_start == end:
                index = end
                continue

            single_period = mark == "." and end_of_marks == index + 1

            if single_period and period_continues_sentence(
                text, start, index, next_start
            ):
                index = end
                continue

        sentence = text[start:end].strip()

        if sentence:
            yield sentence

        start = index = next_start

    tail = text[start:].strip()

    if tail:
        yield tail


def unit_number(section):
    if not isinstance(section, str) or not section.startswith(
        ("Article ", "Annex ", "Art. ")
    ):
        return None

    return section.split()[1].rstrip(",")


def starts_with_heading(sentence, number):
    """True if the unit number is among the first three words"""
    first_words = [word.rstrip(".") for word in sentence.split()[:3]]

    return number in first_words


def ends_with_number(sentence, number):
    """True if the sentence ends with that number and a period."""
    return sentence.split()[-1] == number + "."


def join_first_two(text, sentences):
    """Replace the first two sentences by the passage text that spans both."""
    start = text.find(sentences[0])
    second_start = text.find(sentences[1], start + len(sentences[0]))
    joined = text[start : second_start + len(sentences[1])]

    return [joined] + sentences[2:]


def rejoin_heading(text, sentences, section):
    """Join an article or annex heading that the splitter cut off from its text."""
    number = unit_number(section)

    if number is None:
        return sentences

    first = sentences[0]
    bare_heading = len(first.split()) <= 2 and ends_with_number(first, number)

    if len(sentences) >= 2 and starts_with_heading(first, number) and bare_heading:
        sentences = join_first_two(text, sentences)

    first = sentences[0]

    if (
        len(sentences) >= 2
        and starts_with_heading(first, number)
        and ends_with_number(first, "1")
    ):
        sentences = join_first_two(text, sentences)

    return sentences


def passage_sentences(text, section):
    """The sentences of one retained passage, with a cut heading joined back on."""
    sentences = list(split_sentences(text))

    return rejoin_heading(text, sentences, section)


def sentence_chunks(passages):
    """Return one row per sentence of the retained passages"""
    sentence_lists = [
        passage_sentences(text, section)
        for text, section in zip(passages["text"], passages["section"])
    ]

    rows = passages.assign(text=sentence_lists)

    rows = rows.explode("text", ignore_index=True)

    rows = rows.dropna(subset=["text"])
    rows["chunk_index"] = rows.groupby("doc_id", sort=False).cumcount()
    rows["chunk_id"] = [
        chunk_id(doc_id, index, text)
        for doc_id, index, text in zip(
            rows["doc_id"], rows["chunk_index"], rows["text"]
        )
    ]

    return rows[COLUMNS]


def sentence_parents(passages, sentences):
    """Map each sentence chunk_id to the chunk_id of the passage that it comes from.

    passages: the structural export
    sentences: a sentence export made from passages
    """
    sentences_by_doc = {
        doc_id: group.sort_values("chunk_index")
        for doc_id, group in sentences.groupby("doc_id", sort=False)
    }

    links = []

    for doc_id, doc_passages in passages.groupby("doc_id", sort=False):
        doc_sentences = sentences_by_doc[doc_id]
        sentence_ids = doc_sentences["chunk_id"].tolist()
        sentence_texts = doc_sentences["text"].tolist()
        doc_passages = doc_passages.sort_values("chunk_index")
        position = 0

        for passage_id, passage_text in zip(
            doc_passages["chunk_id"], doc_passages["text"]
        ):
            remaining = "".join(passage_text.split())

            while remaining:
                piece = "".join(sentence_texts[position].split())

                if not remaining.startswith(piece):
                    raise ValueError(f"Sentences of {doc_id} do not match its passages")

                remaining = remaining[len(piece) :]
                links.append((sentence_ids[position], passage_id))
                position += 1

    return pd.DataFrame(links, columns=["chunk_id", "parent_chunk_id"])
