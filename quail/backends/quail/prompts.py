def join_request(node) -> dict:
    labels = dict(node.label_token_ids)
    frame = tuple(node.frame_token_ids)
    if node.partners and node.partners[0] in labels:
        frame += tuple(labels[node.partners[0]])
        labels[node.partners[0]] = ()
    return {
        "anchor": node.anchor,
        "partners": list(node.partners),
        "semantics": node.semantics,
        "selectivity": node.selectivity,
        "written_position": node.written_position,
        "pairs_from": node.pairs_from,
        "frame": frame,
        "labels": labels,
        "tail": node.tail_token_ids,
    }
