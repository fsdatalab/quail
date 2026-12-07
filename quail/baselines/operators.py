from __future__ import annotations

import time

import numpy as np
import pyarrow as pa

from quail.common.pairs import (
    allowed_members,
    members_by_partner,
    pair_partner,
    partner_map,
)
from quail.execution.labels import match_label
from quail.execution.result import (
    answer_table,
    filter_answer_table,
)
from quail.execution.rows import Rows
from quail.execution.spans import held_prefix, read_phrase

SHUFFLE_SEED = 0


def token_list(values) -> list[int]:
    return [int(token) for token in values]


def text_value(values, index: int) -> str:
    value = values[index]
    return value.as_py() if hasattr(value, "as_py") else str(value)

def operator_at_a_time_filter(client, sampling_params, bodies, questions,
                               read_answer, *, body_texts=None,
                               question_texts=None):
    active = list(range(len(bodies)))
    answers = {}
    requests = prompt_tokens = cached_tokens = 0
    started = time.perf_counter()
    stages = []
    for stage_index, question in enumerate(questions):
        evaluated = list(active)
        if body_texts is not None and question_texts is not None:
            prompts = [
                body_texts[index] + question_texts[stage_index]
                for index in evaluated
            ]
        else:
            prompts = [
                {"prompt_token_ids": bodies[index] + list(question)}
                for index in evaluated
            ]
        outputs = (
            client.generate(prompts, sampling_params, use_tqdm=False)
            if prompts else []
        )
        next_active = []
        for document, output in zip(evaluated, outputs):
            answer = bool(read_answer(output))
            answers[(document, stage_index)] = answer
            requests += 1
            prompt_tokens += len(output.prompt_token_ids)
            cached_tokens += int(getattr(output, "num_cached_tokens", 0) or 0)
            if answer:
                next_active.append(document)
        active = next_active
        stages.append({
            "stage": stage_index,
            "num_in": len(evaluated),
            "num_out": len(active),
        })
    return {
        "wall_s": time.perf_counter() - started,
        "survivors": active,
        "answers": answers,
        "requests": requests,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "fresh_tokens": prompt_tokens - cached_tokens,
        "stages": stages,
        "doc_cap": None,
    }


def pipelined_filter(client, sampling_params, bodies, questions, read_answer,
                      tag, *, body_texts=None, question_texts=None):
    if not bodies:
        return {
            "wall_s": 0.0,
            "survivors": [],
            "answers": {},
            "requests": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "fresh_tokens": 0,
            "stages": [],
            "doc_cap": 0,
        }
    result = client.run_filter_sequence(
        sampling_params,
        bodies,
        [list(question) for question in questions],
        read_answer,
        tag=tag,
        body_texts=body_texts,
        question_texts=question_texts,
    )
    stages = []
    for stage in range(1, len(questions) + 1):
        evaluated = [
            document for document in range(len(bodies))
            if (document, stage) in result["answers"]
        ]
        stages.append({
            "stage": stage - 1,
            "num_in": len(evaluated),
            "num_out": sum(
                bool(result["answers"][(document, stage)])
                for document in evaluated
            ),
        })
    return {
        "wall_s": result["wall"],
        "survivors": result["survivors"],
        "answers": {
            (document, stage - 1): bool(answer)
            for (document, stage), answer in result["answers"].items()
        },
        "requests": result["requests"],
        "prompt_tokens": result["prompt_tokens"],
        "cached_tokens": result["cached_tokens"],
        "fresh_tokens": result["prompt_tokens"] - result["cached_tokens"],
        "stages": stages,
        "doc_cap": result["doc_cap"],
    }

def filter_answers(alias, written_positions, answers) -> pa.Table:
    documents = []
    predicates = []
    values = []
    for (document, stage_index), answer in sorted(answers.items()):
        documents.append(int(document))
        predicates.append(int(written_positions[stage_index]))
        values.append(bool(answer))
    return filter_answer_table(alias, documents, predicates, values)


def _generation_counts(outputs) -> dict:
    prompt_tokens = cached_tokens = generated_tokens = fed_back = 0
    for output in outputs:
        prompt_tokens += len(output.prompt_token_ids)
        cached_tokens += int(getattr(output, "num_cached_tokens", 0) or 0)
        generated = len(output.outputs[0].token_ids)
        generated_tokens += generated
        fed_back += max(generated - 1, 0)
    return {
        "prompt_tokens": prompt_tokens, "cached_tokens": cached_tokens,
        "fresh_tokens": prompt_tokens - cached_tokens + fed_back,
        "generated_tokens": generated_tokens,
    }


def classify_documents(client, spec, bodies) -> dict:
    tail = token_list(spec.tail_token_ids)
    longest = max(len(ids) for ids in spec.label_token_ids)
    params = client.decode_params(longest + 1)
    prompts = [{"prompt_token_ids": body + tail} for body in bodies]
    started = time.perf_counter()
    outputs = client.generate(prompts, params, use_tqdm=False) if prompts else []
    wall_s = time.perf_counter() - started
    labels = []
    unmatched = 0
    for output in outputs:
        text = output.outputs[0].text or ""
        label = match_label(text, spec.labels)
        unmatched += label is None
        labels.append(label)
    return {
        "labels": labels,
        "wall_s": wall_s,
        "requests": len(prompts),
        **_generation_counts(outputs),
        "unmatched": unmatched,
    }


def choose_documents(client, spec, bodies) -> dict:
    from quail.baselines.vllm_decision import choice_index, pooling_params

    tail = token_list(spec.tail_token_ids)
    prompts = [{"prompt_token_ids": body + tail} for body in bodies]
    started = time.perf_counter()
    outputs = (client.generate(prompts, pooling_params(spec.option_offsets))
               if prompts else [])
    wall_s = time.perf_counter() - started
    prompt_tokens = sum(len(output.prompt_token_ids) for output in outputs)
    cached_tokens = sum(int(output.num_cached_tokens or 0) for output in outputs)
    return {
        "labels": [spec.labels[choice_index(output)] for output in outputs],
        "wall_s": wall_s,
        "requests": len(prompts),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "fresh_tokens": prompt_tokens - cached_tokens,
        "generated_tokens": 0,
        "unmatched": 0,
    }


def classification_rows(spec, columns, labels) -> Rows:
    rows = Rows(columns, pa.table({spec.output: pa.array(labels, pa.string())}))
    return rows.filter(rows.column(spec.output).is_valid())


def extract_fields(client, specs, bodies, texts, body_texts=None) -> list[dict]:
    if (len(specs) < 2 or not bodies
            or not hasattr(client, "run_extract_fields")):
        extracted, _ = answer_documents(client, specs, (), bodies, texts, body_texts)
        return extracted
    answer_tokens = max(spec.max_answer_tokens for spec in specs)
    run = client.run_extract_fields(
        client.decode_params(answer_tokens), bodies,
        [token_list(spec.tail_token_ids) for spec in specs],
        answer_tokens=answer_tokens, body_texts=body_texts,
        tail_texts=[spec.tail_text for spec in specs])
    return [read_extractions(outputs, texts, run["wall"])
            for outputs in run["outputs"]]


def generate_answers(client, specs, bodies, body_texts=None, *, shuffled=False):
    prompts = [
        body_texts[index] + spec.tail_text if body_texts is not None
        else {"prompt_token_ids": body + token_list(spec.tail_token_ids)}
        for index, body in enumerate(bodies) for spec in specs]
    params = [client.decode_params(spec.max_answer_tokens) for spec in specs]
    order = np.arange(len(prompts))
    if shuffled:
        order = np.random.default_rng(SHUFFLE_SEED).permutation(len(prompts))
    sent = (client.generate([prompts[i] for i in order],
                            [params[i % len(specs)] for i in order],
                            use_tqdm=False)
            if prompts else [])
    outputs = [sent[k] for k in np.argsort(order)]
    return [outputs[q::len(specs)] for q in range(len(specs))]


def answer_documents(client, extracts, maps, bodies, texts, body_texts=None, *,
                     shuffled=False) -> tuple[list[dict], list[dict]]:
    started = time.perf_counter()
    per_spec = generate_answers(client, [*extracts, *maps], bodies, body_texts,
                                shuffled=shuffled)
    wall_s = time.perf_counter() - started
    extracted = [read_extractions(own, texts, wall_s)
                 for own in per_spec[:len(extracts)]]
    mapped = [{"answers": [output.outputs[0].text.strip() for output in own],
               "wall_s": wall_s, "requests": len(own), "doc_cap": None,
               **_generation_counts(own)}
              for own in per_spec[len(extracts):]]
    return extracted, mapped


def map_documents(client, specs, bodies, body_texts=None, *,
                  submission="operator-at-a-time") -> list[dict]:
    params = [client.decode_params(spec.max_answer_tokens) for spec in specs]
    started = time.perf_counter()
    if submission == "pipelined":
        if not hasattr(client, "run_extract_fields"):
            raise ValueError("pipelined maps need a client with a step loop")
        run = client.run_extract_fields(
            params, bodies, [token_list(spec.tail_token_ids) for spec in specs],
            answer_tokens=1, body_texts=body_texts,
            tail_texts=[spec.tail_text for spec in specs])
        per_spec, document_cap = run["outputs"], run["doc_cap"]
    elif submission in ("operator-at-a-time", "shuffled"):
        per_spec = generate_answers(client, specs, bodies, body_texts,
                                    shuffled=submission == "shuffled")
        document_cap = None
    else:
        raise ValueError(f"unknown map submission {submission!r}")
    wall_s = time.perf_counter() - started
    return [{"answers": [output.outputs[0].text.strip() for output in own],
             "wall_s": wall_s, "requests": len(own), "doc_cap": document_cap,
             **_generation_counts(own)}
            for own in per_spec]


def read_extractions(outputs, texts, wall_s: float) -> dict:
    answers, spans = [], []
    unanswered = unaligned = cut = 0
    for output, document in zip(outputs, texts):
        phrase = read_phrase(output.outputs[0].text or "")
        held = None if phrase is None else held_prefix(document, phrase)
        if phrase is None:
            unanswered += 1
        elif held is None:
            unaligned += 1
        elif held[0] != phrase:
            cut += 1
        span = None if held is None else held[1]
        answers.append(None if span is None else document[span[0]:span[1]])
        spans.append(span)
    return {
        "answers": answers,
        "spans": spans,
        "wall_s": wall_s,
        "requests": len(outputs),
        **_generation_counts(outputs),
        "unanswered": unanswered,
        "unaligned": unaligned,
        "cut": cut,
    }


def allowed_members_by_anchor(anchor, partners, anchor_ids, members, pairs) -> list:
    position = partners.index(pair_partner(anchor, partners))
    by_partner = members_by_partner(members, position)
    rows = partner_map(pairs, anchor, partners[position])
    return [allowed_members(rows, by_partner, anchor_id)
            for anchor_id in anchor_ids]


def join_answers(spec, rows, answers, anchor, partners) -> pa.Table:
    columns = {
        alias: [int(row[index]) for row in rows]
        for index, alias in enumerate(spec.aliases)
    }
    return answer_table(
        columns,
        answers,
        "join_answers",
        metadata={
            "anchor": anchor,
            "partners": ",".join(partners),
            "semantics": spec.semantics,
            "written_position": spec.written_position,
            **(
                {"selectivity": spec.selectivity}
                if spec.selectivity is not None else {}
            ),
        },
    )


def request_step(result, **details) -> dict:
    return {
        **details,
        "wall_s": result.get("wall_s", result.get("wall", 0.0)),
        "requests": result.get("requests", details.get("pairs", 0)),
        **{name: result[name] for name in (
            "prompt_tokens", "fresh_tokens", "cached_tokens", "generated_tokens")
           if name in result},
    }
