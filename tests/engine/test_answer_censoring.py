"""Censored answer lengths and eviction priorities."""

from dataclasses import replace

import numpy as np
import pytest
from helpers.fakes import named

from quail.common.answers import remaining_tokens, survival_rows
from quail.common.decode import DecodeCost
from quail.common.work import Work, triangle
from quail.specs import DEVICES, MODELS, QWEN3_4B_FP8


def test_censored_answers_leave_the_risk_set_and_known_lengths_give_the_tokens_left():
    # Answers end at 2, 4, and 6; the censor at 3 leaves two at risk at 4.
    # A zero prior adds no events or risk.
    counts = np.bincount([2, 3, 4, 6], minlength=7)[None]
    events = np.bincount([2, 4, 6], minlength=7)[None]
    curve = survival_rows(counts, events, np.zeros((1, 7)), [6])[0]
    remaining = remaining_tokens(curve)
    survival = np.array([1, 1, .75, .75, .375, .375, 0])
    expected = np.cumsum(survival[::-1])[::-1]
    expected[:-1] /= survival[:-1]
    np.testing.assert_allclose(remaining, expected)
    assert remaining[2] > remaining[4] > remaining[5]

    # an answer of known length has that length minus its written tokens
    # left: three answers end at 4; a zero prior adds no events or risk
    counts = events = np.bincount([4, 4, 4], minlength=7)[None]
    curve = survival_rows(counts, events, np.zeros((1, 7)), [6])[0]
    remaining = remaining_tokens(curve)
    np.testing.assert_allclose(remaining[:5], [4, 3, 2, 1, 0])


def check_hybrid_decode_prices_state_movement_and_compute_from_specs(
        model_name, device_name):
    model, device = MODELS[model_name], DEVICES[device_name]
    cost = DecodeCost.from_specs(model, device)
    work = cost.row_work([16, 16], [0, 0], [16, 16]).total()
    assert work.kv_read == 16
    assert work.state_read == work.state_written == work.tokens == 2
    assert cost.state_seconds > 0
    assert cost.state_seconds == pytest.approx(model.checkpoint_bytes / device.hbm_bw)
    assert cost.seconds(work) > replace(cost, state_seconds=0).seconds(work)
    assert cost.seconds(Work()) == 0
    assert cost.seconds(cost.row_work([]).total()) == 0
    assert cost == DecodeCost.from_specs(
        replace(model, w_mem_bytes=1),
        replace(device, mamf_fp8_flops=1, mamf_bf16_flops=1))


def test_hybrid_decode_prices_state_movement_and_compute_from_specs():
    for model_name, device_name in [
        ("qwen3.5-4b-bf16", "h100-sxm"), ("lfm2-2.6b-bf16", "l40s"),
    ]:
        named(
            f"model_name={model_name} device_name={device_name}",
            check_hybrid_decode_prices_state_movement_and_compute_from_specs,
            model_name=model_name, device_name=device_name)


def test_replay_seconds_prices_projection_and_attention_rooflines_separately():
    cost = DecodeCost.from_specs(QWEN3_4B_FP8, DEVICES["h100-sxm"])
    policy = cost.recompute_cost

    # IMDB-23 regime: compute-bound projections beside KV-bandwidth-bound attention
    imdb_work = Work(tokens=753, pairs=347_000, kv_written=753, kv_read=347_000)
    expected_pass = (
        policy.linear_seconds * 753
        + cost.kv_seconds * (347_000 + 753)
    )
    assert cost.seconds(imdb_work) == pytest.approx(expected_pass)
    replays = cost.replay_seconds(imdb_work, [0, 300, 800, 2500])
    assert replays[0] == 0.0
    assert 0 < replays[1] < replays[2] < replays[3]
    assert replays[2] == pytest.approx(
        800 * policy.linear_seconds + 800 * cost.kv_seconds
    )

    # CUAD-22 / long-prompt regime: both components become compute-bound on rebuild
    cuad_work = cost.row_work([8100] * 20).total()
    cuad_replay = float(cost.replay_seconds(cuad_work, 8100))
    expected_cuad = (
        (policy.linear_seconds * (20 + 8100) - cost.weight_seconds)
        + (policy.pair_seconds * (cuad_work.pairs + triangle(8100))
           - cost.kv_seconds * (cuad_work.kv_read + cuad_work.kv_written))
    )
    assert cuad_replay == pytest.approx(expected_cuad)
    assert cost.gain(cuad_work, cost.row_work([8100]).total(), 200) == pytest.approx(
        200 * cost.weight_seconds / 20
    )

    # Small weight-bound and KV-bound pass still prices KV writes for short rebuilds
    small_work = cost.row_work([300] * 30).total()
    assert float(cost.replay_seconds(small_work, 50)) == pytest.approx(
        50 * cost.kv_seconds
    )

    # Empty pass pays zero for zero tokens and at least weight reads for positive tokens
    empty = cost.replay_seconds(Work(), [0, 50, 800])
    assert empty[0] == 0.0
    assert empty[1] > cost.weight_seconds
    assert empty[2] > empty[1]

    # Sliding-window models include sliding KV writes in attention memory
    sliding_cost = DecodeCost.from_specs(
        MODELS["gemma-4-12b-fp8"], DEVICES["h100-sxm"]
    )
    sliding_work = sliding_cost.row_work([460] * 753).total()
    sliding_replay = float(sliding_cost.replay_seconds(sliding_work, 800))
    assert sliding_replay > 0
    assert sliding_replay >= 800 * (
        sliding_cost.kv_seconds + sliding_cost.sliding_kv_seconds
    )
