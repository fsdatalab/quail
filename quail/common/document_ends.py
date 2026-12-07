from quail.common.tokens import concat_tokens


def document_ends(last, tail, tokenizer) -> tuple:
    tail = [int(token) for token in tail]
    out = []
    for token in last:
        text = tokenizer.decode([int(token), *tail]).decode("utf-8", "replace")
        joined = [int(t) for t in tokenizer(text)]
        if tokenizer.decode(joined).decode("utf-8", "replace") != text:
            joined = [int(token), *tail]
        out.append((int(token), tuple(joined)))
    return tuple(out)


def ends_for(entries, alias, tail) -> dict | None:
    tail = tuple(tail)
    for entry_alias, entry_tail, joins in entries:
        if entry_alias == alias and tuple(entry_tail) == tail:
            return dict(joins)
    return None


def joined_state(document, tail, ends):
    if not len(document):
        return list(tail)
    if ends is None:
        raise ValueError("the plan joined no document ends with this tail; "
                         "plan the query on its documents' exact tokens")
    last = int(document[-1])
    if last not in ends:
        raise ValueError(f"the plan joined no document ending in token {last}")
    return concat_tokens(document[:-1], list(ends[last]))
