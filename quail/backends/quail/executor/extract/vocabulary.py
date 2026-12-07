import numpy as np
import pyarrow as pa

from quail.common.tokens import Tokenizer, TokenView


def same_word(token) -> str:
    if not isinstance(token, str):
        return ""
    text = token[1:] if token.startswith("Ġ") else token
    return text.lower() if text and "Ġ" not in text and "Ċ" not in text else ""


def word_index(vocab: list) -> tuple[dict, list, np.ndarray]:
    variants = {}
    key_ids = {}
    key_of = []
    for index, token in enumerate(vocab):
        key = same_word(token)
        if key:
            variants.setdefault(key, []).append(index)
        else:
            key = index
        key_of.append(key_ids.setdefault(key, len(key_ids)))
    return variants, list(key_ids), np.array(key_of, dtype=np.int64)


class Vocabulary:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.vocab = tokenizer.token_texts()
        self.is_stop = np.zeros(len(self.vocab), dtype=bool)
        self.is_stop[list(tokenizer.stop_ids)] = True
        self.variants, self.keys, self.key_of = word_index(self.vocab)
        self._options = [None] * len(self.keys)
        self._fillers = [None] * len(self.vocab)

    def options(self, kid: int) -> tuple:
        found = self._options[kid]
        if found is None:
            key = self.keys[kid]
            if isinstance(key, str) and key.isascii():
                pairs = [(t, j) for j in range(len(key), 0, -1)
                         for t in self.variants.get(key[:j], [])]
            elif isinstance(key, str):
                pairs = [(t, len(key)) for t in self.variants[key]]
            else:
                pairs = [(key, len(self.vocab[key]))]
            found = (np.array([t for t, _ in pairs], dtype=np.int64),
                     np.array([j for _, j in pairs], dtype=np.int64))
            self._options[kid] = found
        return found

    def option_table(self, kids):
        kids = np.unique(np.asarray(kids, dtype=np.int64))
        options = [self.options(int(kid)) for kid in kids]
        counts = np.zeros(len(self.keys), dtype=np.int64)
        counts[kids] = [len(tokens) for tokens, _ in options]
        tokens = np.concatenate([tokens for tokens, _ in options]) if options else []
        lengths = np.concatenate([lengths for _, lengths in options]) if options else []
        return (np.r_[0, np.cumsum(counts)], np.asarray(tokens, dtype=np.int64),
                np.asarray(lengths, dtype=np.int64))

    def filler(self, token: int, length: int) -> list:
        text = self.vocab[token]
        text = text[1:] if text.startswith("Ġ") else text
        if length >= len(text):
            return []
        cached = self._fillers[token]
        if cached is None:
            cached = self._fillers[token] = [None] * len(text)
        found = cached[length]
        if found is None:
            found = cached[length] = self.tokenizer(text[length:])
        return found

    def encode_packed(self, texts):
        texts = pa.array(texts, type=pa.large_string()).to_pylist()
        ids, ranges, boundaries = self.tokenizer.encode_packed(texts)
        return (np.frombuffer(ids, dtype="<i8"),
                np.frombuffer(ranges, dtype="<i8").reshape(-1, 2),
                np.frombuffer(boundaries, dtype="<i8"))

    def encode_batch(self, texts) -> list:
        if not len(texts):
            return []
        ids, ranges, boundaries = self.encode_packed(texts)
        return [(ids[start:end], ranges[start:end])
                for start, end in zip(boundaries[:-1], boundaries[1:])]

    def document_batch(self, texts, stored) -> list[TokenView]:
        missing = [index for index, tokens in enumerate(stored)
                   if not isinstance(tokens, TokenView)
                   or tokens.character_offsets is None]
        result = list(stored)
        encoded = self.encode_batch([texts[index] for index in missing])
        for index, (ids, offsets) in zip(missing, encoded):
            bounds = np.asarray(offsets, dtype=np.int64).reshape(-1)
            result[index] = TokenView(
                pa.array(ids, type=pa.int32()),
                pa.FixedSizeListArray.from_arrays(pa.array(bounds), 2))
        return result
