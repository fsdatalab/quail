"""Set-attention costs: one pass, a join's passes, and pass groups."""

from helpers.rust_cost import cost_model

from quail.specs import D1_2B_BF16, H100_SXM


def _groups(selectivities, questions=50, state=300.0, longest=300,
            chunk=8192, header=0):
    rows = [5000.0]
    for selectivity in selectivities[:-1]:
        rows.append(rows[-1] * selectivity)
    return _groups_of(rows, questions, state, longest, chunk, header)


def _groups_of(rows, questions=50, state=300.0, longest=300, chunk=8192, header=0):
    return cost_model().choose_pass_groups(
        [questions] * len(rows), rows, state, longest,
        D1_2B_BF16.name, H100_SXM.name, chunk, 16, header)


def test_a_pass_group_holds_filters_that_keep_many_rows_and_fit_one_chunk():
    # a filter that keeps few rows gets its own pass group
    assert _groups([0.02, 0.5, 0.5]) == [0, 1, 1]
    # 300 + 50 + 3 * (50 + 5) = 515 tokens fit 520; a fifth question does not
    assert _groups([1.0] * 5, chunk=520, header=5) == [0, 0, 0, 0, 1]


def test_a_pass_group_asks_each_document_its_largest_member_asks():
    # a precondition lets the first question ask half of 5,000 rows; one
    # pass over every row answers both for less than two passes
    assert _groups_of([2500.0, 5000.0]) == [0, 0]
    # the first question asks 100 rows: a pass of its own is cheaper
    assert _groups_of([100.0, 5000.0]) == [0, 1]
