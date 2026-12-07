import re


def read_phrase(decoded: str) -> str | None:
    return decoded.strip() or None


def locate_span(document: str, phrase: str) -> tuple[int, int] | None:
    start = document.find(phrase)
    if start >= 0:
        return start, start + len(phrase)
    words = phrase.split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(word) for word in words)
    match = re.search(pattern, document, re.IGNORECASE)
    return None if match is None else match.span()


def _word_span(document: str, phrase: str) -> tuple[int, int] | None:
    words = phrase.split()
    if not words:
        return None
    head = r"(?<!\w)" if phrase.strip()[0].isalnum() else ""
    tail = r"(?!\w)" if phrase.strip()[-1].isalnum() else ""
    for pattern, flags in ((re.escape(phrase.strip()), 0),
                           (r"\s+".join(re.escape(word) for word in words),
                            re.IGNORECASE)):
        match = re.search(head + pattern + tail, document, flags)
        if match is not None:
            return match.span()
    return None


def held_prefix(document: str, phrase: str) -> tuple[str, tuple[int, int]] | None:
    ends = [match.end() for match in re.finditer(r"\w+|[^\w\s]", phrase)]
    low, high = 0, len(ends)
    while low < high:
        middle = (low + high + 1) // 2
        if _word_span(document, phrase[:ends[middle - 1]]) is None:
            high = middle - 1
        else:
            low = middle
    if low == 0:
        return None
    prefix = phrase[:ends[low - 1]].strip()
    return prefix, _word_span(document, prefix)
