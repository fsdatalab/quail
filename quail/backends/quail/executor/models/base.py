from contextlib import nullcontext


def overlaid_rows(torch, num_tokens, device, *layouts):
    flat = torch.zeros(num_tokens * max(sum(layout) for layout in layouts),
                       dtype=torch.bfloat16, device=device)
    views = []
    for layout in layouts:
        start, tensors = 0, []
        for width in layout:
            end = start + num_tokens * width
            tensors.append(flat[start:end].view(num_tokens, width))
            start = end
        views.append(tensors)
    return views


class ModelPipeline:
    engine = None
    max_chunk_tokens = None
    warm_tokens = (64, 128, 256, 512, 1024, 2048)
    canvas_ids = ()
    canvas_answer_row = 0
    needs_pages = False
    mask = "causal"
    masks = ("causal",)
    tree_attention = True
    gemm_warmup = True
    warm_row_classes = True
    warm_joins = True
    piecewise_graphs = None
    whole_sequences = False
    forward_hook = None

    def forward_chunk(self, chunk):
        raise NotImplementedError

    def linears(self):
        raise NotImplementedError

    def convolutions(self):
        return ()

    def forward_context(self, num_tokens):
        return nullcontext()


    def boundary(self, num_tokens, device) -> dict:
        raise NotImplementedError

    def bucket_boundary(self, num_tokens, device) -> dict:
        return {}

    def piece(self, index, buffers):
        raise NotImplementedError

    def mixer(self, index, buffers, chunk):
        raise NotImplementedError
