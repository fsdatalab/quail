import math

import numpy as np

from quail.labels import decode_runs, fed_nodes, label_trie


def match_label(text: str, labels) -> str | None:
    answer = text.strip()
    first, _, rest = answer.partition("\n")
    if first.strip().casefold() == "thought":
        answer = rest.strip()
    if answer.casefold().startswith("answer:"):
        answer = answer[len("answer:"):]
    answer = answer.strip().split("\n", 1)[0].strip().casefold()
    best = None
    for index, label in enumerate(labels):
        candidate = label.casefold()
        if answer.startswith(candidate) and (
                best is None or len(candidate) > len(labels[best].casefold())):
            best = index
    return None if best is None else labels[best]


def letter_scores(label_ids, targets, logprobs) -> np.ndarray:
    column = {token: index for index, token in enumerate(targets)}
    return np.asarray([float(logprobs[column[ids[0]]]) for ids in label_ids],
                      dtype=np.float64)


def best_label(scores) -> int:
    return int(np.argmax(scores))


class GreedyDecoder:
    def __init__(self, label_ids, targets, documents, cue):
        self.label_ids = [tuple(ids) for ids in label_ids]
        self.trie = label_trie(label_ids)
        self.leaf = {}
        for label, ids in enumerate(self.label_ids):
            self.leaf.setdefault(ids, label)
        if any(node in self.leaf for node in self.trie):
            raise ValueError("a label is a proper prefix of another label")
        self.runs = decode_runs(label_ids)
        self.suffixes = [[cue, *self.runs.runs[0]], *self.runs.runs[1:]]
        self.rounds = self.runs.rounds
        self.order = {}
        for label, ids in enumerate(self.label_ids):
            for token in ids:
                self.order.setdefault(token, label)
        self.column = {token: i for i, token in enumerate(targets)}
        self.node = [self.runs.first] * documents
        self.pending = [0] * documents
        self.label = np.full(documents, -1, dtype=np.int64)
        self.tokens = 0

    def requests(self, document):
        if self.label[document] >= 0:
            return None
        index = self.pending[document]
        self.tokens += len(self.suffixes[index])
        return [index]

    def update(self, document, row):
        node = self.node[document]
        if node in self.leaf:
            self.label[document] = self.leaf[node]
            return
        best = min(self.trie[node],
                   key=lambda token: (-float(row[self.column[token]]),
                                      self.order[token]))
        target, run = self.runs.after[node, best]
        if run is None:
            self.label[document] = self.leaf[target]
        else:
            self.node[document] = target
            self.pending[document] = run


def trie_paths(label_ids, read=None) -> list:
    trie = label_trie(label_ids)
    if read is None:
        read = set(trie)
    fed = fed_nodes(read)
    paths = []
    placed = {}

    def extend(path, node):
        placed[node] = (path, len(paths[path][0]))
        paths[path][0].append(node)
        children = [node + (token,) for token in trie[node]
                    if node + (token,) in fed]
        for index, child in enumerate(children):
            if index == 0:
                extend(path, child)
            else:
                paths.append(([], len(child), []))
                extend(len(paths) - 1, child)

    paths.append(([], 0, []))
    extend(0, ())
    for index, (nodes, _, gathers) in enumerate(paths):
        if index == 0:
            continue
        parent = nodes[0][:-1]
        counts = {}
        for depth in range(len(parent) + 1):
            path, row = placed[tuple(parent[:depth])]
            counts[path] = max(counts.get(path, 0), row + 1)
        gathers.extend(sorted(counts.items()))
    return paths


def path_reads(paths, read=None) -> list[bool]:
    return [read is None or node in read
            for nodes, _, _ in paths for node in nodes]


def tree_scores(label_ids, paths, targets, logprobs, read=None) -> np.ndarray:
    row_of = {}
    for node, is_read in zip((node for nodes, _, _ in paths for node in nodes),
                             path_reads(paths, read)):
        if is_read:
            row_of[node] = len(row_of)
    column = {token: index for index, token in enumerate(targets)}

    def logprob(ids, start=0):
        return sum(float(logprobs[row_of[ids[:depth]], column[ids[depth]]])
                   for depth in range(start, len(ids)) if ids[:depth] in row_of)

    paths = [tuple(ids) for ids in label_ids]
    taken = dict.fromkeys(paths, 0.0)
    for ids in taken:
        for depth in range(len(ids) - 1, 0, -1):
            if ids[:depth] in taken:
                taken[ids[:depth]] += math.exp(logprob(ids, depth))
                break
    scores = np.empty(len(paths), dtype=np.float64)
    for label, ids in enumerate(paths):
        scores[label] = (logprob(ids) + math.log1p(-taken[ids])
                         if taken[ids] < 1.0 else -math.inf)
    return scores
