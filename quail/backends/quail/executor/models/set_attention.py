"""Full attention over a shared state and isolated questions."""

from quail.backends.quail.executor.models import lfm3_kernels as kernels


def set_attention(engine, q, k, v, meta):
    """Full attention under set attention, for passes of several questions.

    The state reads its whole sequence. Each question reads its
    state and itself; the two reads merge by log-sum-exp.
    """
    torch, fa, plan = engine.torch, engine._fa, meta["set_rows"]
    if plan is None:
        cu, longest = meta["cu_a"], meta["max_a"]
        out, _ = fa(q, k, v, cu, cu, longest, longest, causal=False)
        return out
    out = torch.empty_like(q)
    state, asked = plan["state"], plan["asked"]
    state_out, _ = fa(q.index_select(0, state), k, v, plan["cu_state"],
                      meta["cu_a"], plan["max_state"], meta["max_a"],
                      causal=False)
    out.index_copy_(0, state, state_out)
    q_asked = q.index_select(0, asked)
    read = plan["read_state"]
    over_state, lse_state = fa(
        q_asked, k.index_select(0, read), v.index_select(0, read),
        plan["cu_asked"], plan["cu_read"], plan["max_asked"],
        plan["max_read"], causal=False)
    own, lse_own = fa(
        q_asked, k.index_select(0, asked), v.index_select(0, asked),
        plan["cu_own"], plan["cu_own"], plan["max_own"], plan["max_own"],
        causal=False)
    return kernels.merge_questions(
        out, asked, over_state, lse_state.contiguous(), own,
        lse_own.contiguous())


def plan_set_rows(engine, chunk, meta, stage=None):
    """Row indices and bounds of the set attention calls, or None.

    A chunk whose every sequence is one question reads each sequence
    in both directions with one call; it needs no plan.
    """
    import numpy as np

    from quail.backends.quail.executor.chunk import _Rows

    passes = meta.get("passes", ())
    if not any(len(p) == 3 and len(p[2]) > 1 for p in passes):
        return None
    state, asked, read = _Rows(), _Rows(), _Rows()
    cu_state, cu_asked, cu_read, cu_own = [0], [0], [0], [0]
    for entry in passes:
        if len(entry) == 2:
            (first, state_end), questions = entry, ()
        else:
            first, state_end, questions = entry
        state_length = state_end - first
        state.run(first, state_length)
        cu_state.append(cu_state[-1] + state_length)
        if not questions:
            continue
        total = int(sum(questions))
        asked.run(state_end, total)
        read.run(first, state_length)
        cu_asked.append(cu_asked[-1] + total)
        cu_read.append(cu_read[-1] + state_length)
        for length in questions:
            cu_own.append(cu_own[-1] + int(length))
    torch, device = engine.torch, chunk.input_ids.device

    def rows(name, parts):
        arr = parts.joined()
        if stage is not None:
            return stage(name, arr, torch.int64)
        return torch.from_numpy(arr).to(device)

    def bounds(name, values):
        arr = np.asarray(values, dtype=np.int32)
        if stage is not None:
            return stage(name, arr, torch.int32)
        return torch.tensor(values, dtype=torch.int32, device=device)

    def widest(values):
        return int(np.diff(values).max())

    return dict(
        state=rows("set_state", state), asked=rows("set_asked", asked),
        read_state=rows("set_read", read),
        cu_state=bounds("set_cu_state", cu_state),
        cu_asked=bounds("set_cu_asked", cu_asked),
        cu_read=bounds("set_cu_read", cu_read),
        cu_own=bounds("set_cu_own", cu_own),
        max_state=widest(cu_state), max_asked=widest(cu_asked),
        max_read=widest(cu_read), max_own=widest(cu_own))
