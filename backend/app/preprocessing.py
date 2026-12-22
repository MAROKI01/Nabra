"""Conservative Darija normalization for the existing sentiment ensemble."""

import re


def repeat_letters(text):
    # Restrict de-elongation to recognizable sentiment words. Three or more
    # repeated letters are expressive in these words; keep other words intact.
    known = {"زوين", "زوينة", "مزيان", "مزيانة", "بزاف", "خايب", "خايبة",
             "عيان", "عيانة", "واعر", "واعرة", "ناضي", "ناضية"}

    def replace(match):
        word = match.group()
        shorter = re.sub(r"(.)\1{2,}", r"\1", word)
        return shorter if shorter in known else word

    return re.sub(r"[\u0621-\u064a]+", replace, text)


def arabic_spelling(text):
    # Complete expressions only: preserve negation scope in longer reviews.
    phrase = re.sub(r"\s+", "", text.strip(".!?؟،؛… \t\n"))
    variants = {
        "مخدماش": "ما كيخدمش", "ماخدماش": "ما كيخدمش",
        "ماكاتخدمش": "ما كيخدمش", "مكاتخدمش": "ما كيخدمش",
        "مكيخدمش": "ما كيخدمش",
    }
    return variants.get(phrase, text)


def arabizi_spelling(text):
    # Recognize common standalone transliteration alternatives, without
    # rewriting product identifiers or code-switched sentences.
    phrase = re.sub(r"\s+", "", text.strip(".!?؟،؛… \t\n").lower())
    variants = {
        "zwiiin": "zwin", "zwine": "zwin", "zwiiina": "zwina",
        "mzyan": "mezian", "mziyan": "mezian", "mzyane": "mezian",
        "makaykhdemch": "ma khdamch", "makaykhdamch": "ma khdamch",
        "ma3jbnish": "ma 3jebnich",
    }
    return variants.get(phrase, text)


def slang(text):
    # "واعر" can mean either excellent or difficult. Keep ambiguous slang.
    phrase = text.strip(".!?؟،؛… \t\n")
    variants = {"ناضي": "مزيان", "ناضية": "مزيانة"}
    return variants.get(phrase, text)


def emoji(text):
    # Only unambiguous emoji-only opinions; mixed text/emoji retains context.
    phrase = text.strip().replace("\ufe0f", "")
    variants = {"😊": "مزيان", "😍": "عجبني بزاف", "👍": "مزيان",
                "😡": "ما عجبنيش", "👎": "ما عجبنيش"}
    if phrase and phrase[0] in variants and all(char == phrase[0] for char in phrase):
        return variants[phrase[0]]
    return text


NORMALIZERS = (repeat_letters, arabic_spelling, arabizi_spelling, slang, emoji)


def normalize_darija(text):
    for normalize in NORMALIZERS:
        text = normalize(text)
    return text


def sentiment_vocabulary(text):
    """Normalize complete, explicit quality judgments into Darija equivalents."""
    phrase = re.sub(r"\s+", " ", text.strip(".!?؟،؛… \t\n"))
    if re.fullmatch(r"(?:ال)?جودة رديئة(?: جدا)?", phrase):
        return "الجودة خايبة بزاف" if phrase.endswith(" جدا") else "الجودة خايبة"
    if re.fullmatch(r"(?:ال)?(?:منتج|منتوج) دون المستوى|دون المستوى", phrase):
        return "منتوج خايب"
    if re.fullmatch(r"(?:ال)?جودة عالية", phrase):
        return "جودة مزيانة بزاف"
    if re.fullmatch(r"(?:ال)?(?:منتج|منتوج) جيد (?:ذو|دو) جودة عالية", phrase):
        return "منتوج زوين الجودة مزيانة"
    return text


MODERATE_OPINION = re.compile(
    r"(?:(?:(?:ال)?(?:منتوج|منتج|جودة|نوعية|عطر))\s+)?"
    r"(?:عادي(?:ة)?(?:\s+جدا)?|متوسط(?:ة)?(?:\s+الجودة)?|مقبول(?:ة)?|"
    r"لا\s?بأس\s+(?:به|بها)|ما\s?بيها?ش|دايزة|قاضي(?:ة)?\s+(?:ال)?غرض|قاضي\s+غراض)"
    r"(?:\s+شكرا)?", re.I,
)
MODERATE_LATIN = re.compile(
    r"(?:ma\s?biha?ch|ma\s?bihech|pas\s+mal(?:\s+o\s+safi)?|"
    r"(?:qualit[eé]\s+)?moyen(?:ne)?(?:\s+متوسط الجودة)?)", re.I,
)


def moderate_opinion(text):
    """Use a canonical equivalent for complete, moderate assessments."""
    phrase = re.sub(r"\s+", " ", text.strip(".!?؟،؛… \t\n"))
    if MODERATE_OPINION.fullmatch(phrase) or MODERATE_LATIN.fullmatch(phrase):
        return "لا بأس به"
    return text


CONTRAST = re.compile(r"(?<!\w)(?:ولكن|لكن|ولاكن|walakin|walaken|mais|but)(?!\w)", re.I)
EXTENDED_CONTRAST = re.compile(
    r"(?<!\w)(?:و\s*لكن|ولاكن|و\s*لاكن|لاكن|لكن|walakin|walaken|walkin|wlkin|wlkn|wlk|"
    r"mais|mes|ms|but|ghir\s+howa|ghi\s+howa|غير\s+هو)(?!\w)", re.I,
)


def contrast_clauses(text, extended=False):
    """Split a single explicit contrast into two clauses for separate scoring."""
    parts = (EXTENDED_CONTRAST if extended else CONTRAST).split(text)
    if len(parts) == 2 and all(part.strip(" ,،;؛.!?؟\n\t") for part in parts):
        return tuple(part.strip(" ,،;؛.!?؟\n\t") for part in parts)
    return None
