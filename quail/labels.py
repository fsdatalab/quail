from dataclasses import dataclass

LETTERS_SCORING = "letters"
TREE_SCORING = "trie_tree"
DECODE_SCORING = "trie_decode"
DECISION_SCORING = "decision_choice"
SET_CHOICE_SCORING = "set_choice"


def label_trie(label_ids) -> dict[tuple[int, ...], list[int]]:
    children = {}
    for ids in label_ids:
        if not ids:
            raise ValueError("a label has no tokens")
        for depth in range(len(ids)):
            children.setdefault(tuple(ids[:depth]), set()).add(ids[depth])
    return {prefix: sorted(tokens) for prefix, tokens in children.items()}


def choice_nodes(label_ids) -> set:
    trie = label_trie(label_ids)
    return {node for node, tokens in trie.items() if len(tokens) > 1}


def read_nodes(label_ids) -> set:
    trie = label_trie(label_ids)
    ends = {tuple(ids) for ids in label_ids}
    return {()} | {node for node, tokens in trie.items()
                   if len(tokens) > 1 or node in ends}


@dataclass(frozen=True)
class DecodeRuns:
    runs: list
    first: tuple
    after: dict
    rounds: int


def decode_runs(label_ids) -> DecodeRuns:
    trie = label_trie(label_ids)
    choices = choice_nodes(label_ids)

    def follow(node):
        while node in trie and node not in choices:
            node = node + (trie[node][0],)
        return node

    first = follow(())
    runs = [list(first) if first in trie else []]
    after = {}
    reads = {first: 1}
    for node in sorted(choices, key=len):
        for token in trie[node]:
            target = follow(node + (token,))
            reads[target] = reads[node] + (target in trie)
            if target in trie:
                runs.append(list(target[len(node):]))
                after[node, token] = (target, len(runs) - 1)
            else:
                after[node, token] = (target, None)
    rounds = max(reads[node] for node in reads if node not in trie)
    return DecodeRuns(runs, first, after, rounds)


def fed_nodes(read) -> set:
    return {node[:depth] for node in read for depth in range(len(node) + 1)}
