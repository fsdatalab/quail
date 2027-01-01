"""End-to-end CPU SQL queries across model families, memory pressure, and metrics."""

import json

import pyarrow as pa
import pytest
from helpers.audio import wav
from helpers.images import jpeg, png
from helpers.oracle import Oracle, finish, oracle_executor
from helpers.sessions import TOKENIZER

import quail
from quail.api.config import EngineConfig
from quail.catalog import DocumentProvider
from quail.physical.plan import Refusal


def _session(model: str, tables: dict[str, pa.Table],
             device: str = "h100-sxm"):
    session = quail.Session(
        EngineConfig(model=model, device=device), tokenizer=TOKENIZER)
    for name, table in tables.items():
        session.register(name, DocumentProvider.from_table(table, id_col="id"))
    return session


def _shared_corpus(count: int = 8, repeats: int = 3) -> dict[str, pa.Table]:
    prefix = "Standard lease agreement terms between landlord and tenant. " * repeats
    return {
        "contracts": pa.table({
            "id": [f"c{i}" for i in range(count)],
            "region": [i % 2 for i in range(count)],
            "body": [
                f"{prefix}Contract {i} ends on March {i + 1}, 2027. "
                f"Rent is ${1000 + i * 100} per month."
                for i in range(count)
            ],
        }),
        "clauses": pa.table({
            "id": ["k0", "k1", "k2"],
            "region": [0, 1, 0],
            "clause": ["termination date", "monthly rent", "renewal notice"],
        }),
    }


def test_a_join_a_map_and_an_extraction_fit_a_small_arena_and_report_gpu_time(
        monkeypatch, tmp_path):
    trace_path = tmp_path / "extract.jsonl"
    monkeypatch.setenv("QUAIL_EXTRACT_TRACE", str(trace_path))
    tables = _shared_corpus(8)
    with _session("qwen3-4b-fp8", tables) as session:
        query = session.sql("""
            SELECT c.id, k.id AS clause_id,
                   AI.MAP(c.body, 'Summarize.', 20) AS summary,
                   AI.EXTRACT(c.body, {
                       'end_date': 'When does it end?',
                       'rent': 'What is the rent?'
                   }) AS details
            FROM contracts c
            JOIN clauses k
              ON c.region = k.region
             AND AI_FILTER(PROMPT('Does {0} cover {1}?', c.body, k.clause))
            WHERE AI_FILTER(PROMPT('Is {0} active?', c.body))
            ORDER BY c.id, k.id
        """)
        oracle = Oracle(
            filters={"c": {"active": [i % 2 == 0 for i in range(8)]}},
            joins={("c", "k"): lambda c, k: (c + k) % 2 == 0},
            maps=lambda spec, doc: f"sum {doc} ok",
            answers=lambda spec, doc: (
                f"March {doc + 1}, 2027" if "end" in spec.question
                else f"${1000 + doc * 100}"
            ),
            arena_pages=96,
            chunk_tokens=256,
            gpu_timing=True,
            check_kv=True,
        )
        result = finish(query, oracle)
        rows = result.collect().to_pylist()
    expected = [
        {
            "c.id": f"c{c}",
            "clause_id": f"k{k}",
            "summary": f"sum {c} ok",
            "details": {
                "end_date": f"March {c + 1}, 2027",
                "rent": f"${1000 + c * 100}",
            },
        }
        for c in range(8) if c % 2 == 0
        for k in range(3) if (c % 2 == [0, 1, 0][k]) and (c + k) % 2 == 0
    ]
    assert rows == expected
    metrics = result.report["node_metrics"].values()
    assert sum(m["gpu_s"] for m in metrics) > 0
    assert sum(m["chunks"] for m in metrics) > 0
    assert sum(m["fresh_tokens"] for m in metrics) > 0
    records = [json.loads(line) for line in trace_path.read_text().splitlines()]
    assert records


@pytest.mark.parametrize("model", ["qwen3.5-2b-bf16", "qwen3.5-4b-bf16"])
def test_hybrid_gdn_shared_prefix_and_state_slot_pressure(model):
    tables = _shared_corpus(6)
    with _session(model, tables) as session:
        query = session.sql("""
            SELECT c.id, k.id AS clause_id,
                   AI.CLASSIFY(PROMPT('Risk of {0}?', c.body),
                               ARRAY['low', 'high']) AS risk,
                   AI.MAP(c.body, 'Name the month.', 8) AS month,
                   AI.EXTRACT(c.body, {'end_date': 'End date?'}) AS info
            FROM contracts c
            JOIN clauses k
              ON AI_FILTER(PROMPT('Does {0} mention {1}?', c.body, k.clause))
            WHERE AI_FILTER(PROMPT('Is {0} valid?', c.body))
            ORDER BY c.id, k.id
        """)
        oracle = Oracle(
            filters={"c": {"valid": [True, False, True, True, False, True]}},
            joins={("c", "k"): lambda c, k: k == (c % 3)},
            labels=lambda spec, ids: "high" if ids[0] % 2 else "low",
            maps=lambda spec, doc: f"march {doc}",
            answers=lambda spec, doc: f"March {doc + 1}, 2027",
            arena_pages=96,
            state_slots=12,
            chunk_tokens=256,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    expected = [
        {
            "c.id": f"c{c}",
            "clause_id": f"k{c % 3}",
            "risk": "high" if c % 2 else "low",
            "month": f"march {c}",
            "info": {"end_date": f"March {c + 1}, 2027"},
        }
        for c in (0, 2, 3, 5)
    ]
    assert rows == expected


def test_a_sliding_window_model_reads_documents_longer_than_its_window():
    # each contract is about 1,280 tokens; the model's window is 1,024
    tables = _shared_corpus(5, repeats=28)
    with _session("diffusion-gemma-26b-a4b-fp8", tables) as session:
        query = session.sql("""
            SELECT c.id, k.id AS clause_id,
                   AI.CLASSIFY(PROMPT('Tone of {0}?', c.body),
                               ARRAY['formal', 'casual']) AS tone
            FROM contracts c
            JOIN clauses k
              ON AI_FILTER(PROMPT('Does {0} discuss {1}?', c.body, k.clause))
            WHERE AI_FILTER(PROMPT('Is {0} signed?', c.body))
            ORDER BY c.id, k.id
        """)
        oracle = Oracle(
            filters={"c": {"signed": [True, True, False, True, False]}},
            joins={("c", "k"): lambda c, k: (c + k) % 2 == 0},
            labels=lambda spec, ids: "formal" if ids[0] == 0 else "casual",
            arena_pages=160,
            sliding_pages=160,
            chunk_tokens=256,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    expected = [
        {
            "c.id": f"c{c}",
            "clause_id": f"k{k}",
            "tone": "formal" if c == 0 else "casual",
        }
        for c in (0, 1, 3)
        for k in range(3) if (c + k) % 2 == 0
    ]
    assert rows == expected


def test_set_attention_model_pass_groups_end_to_end():
    tables = {
        "reviews": pa.table({
            "id": [f"r{i}" for i in range(5)],
            "body": [f"Review {i}: " + "great film " * 20 for i in range(5)],
        }),
    }
    with _session("d1-2b-bf16", tables) as session:
        query = session.sql("""
            SELECT r.id,
                   AI.CLASSIFY(PROMPT('Mood of {0}?', r.body),
                               ARRAY['happy', 'sad']) AS mood,
                   AI.SCORE(PROMPT('Quality of {0}?', r.body)) AS score
            FROM reviews r
            WHERE AI_FILTER(PROMPT('Is {0} positive?', r.body))
              AND AI_FILTER(PROMPT('Is {0} detailed?', r.body))
            ORDER BY r.id
        """)
        oracle = Oracle(
            filters={"r": {
                "positive": [True, False, True, True, False],
                "detailed": [True, True, False, True, True],
            }},
            labels=lambda spec, ids: "happy" if ids[0] == 0 else "sad",
            scores=lambda spec, ids: 0.8 if ids[0] == 0 else 0.2,
            gpu_timing=True,
        )
        result = finish(query, oracle)
        rows = result.collect().to_pylist()
    assert [row["r.id"] for row in rows] == ["r0", "r3"]
    assert [row["mood"] for row in rows] == ["happy", "sad"]
    assert rows[0]["score"] == pytest.approx(0.8, abs=1e-3)
    assert rows[1]["score"] == pytest.approx(0.2, abs=1e-3)
    assert sum(m["gpu_s"] for m in result.report["node_metrics"].values()) > 0


def test_set_attention_filters_classified_cte_and_projects_single_ai_if():
    tables = {
        "docs": pa.table({
            "id": ["d0", "d1", "d2"],
            "body": [
                "git status && rg -n hello src",
                "ls -la",
                "rg -n world tests",
            ],
        }),
    }
    with _session("d1-2b-bf16", tables) as session:
        filtered = session.sql("""
            WITH c AS (
                SELECT d.id,
                       AI.CLASSIFY(d.body, ['none', 'constructive', 'skipped'])
                           AS label
                FROM docs d
            )
            SELECT c.id, c.label FROM c WHERE c.label <> 'none' ORDER BY c.id
        """)
        assert finish(
            filtered,
            Oracle(labels=["none", "constructive", "skipped"]),
        ).collect().to_pylist() == [
            {"c.id": "d1", "c.label": "constructive"},
            {"c.id": "d2", "c.label": "skipped"},
        ]

        projected = session.sql("""
            SELECT d.id, AI.IF(PROMPT('Does this use rg? {0}', d.body)) AS is_search
            FROM docs d ORDER BY d.id
        """)
        assert finish(
            projected,
            Oracle(filters={"d": {"Does this use rg": [True, False, True]}}),
        ).collect().to_pylist() == [
            {"d.id": "d0", "is_search": True},
            {"d.id": "d1", "is_search": False},
            {"d.id": "d2", "is_search": True},
        ]

        cased = session.sql("""
            SELECT d.id,
                   CASE WHEN AI.IF(PROMPT('Does this use rg? {0}', d.body))
                        THEN 'yes' ELSE 'no' END AS tag
            FROM docs d ORDER BY d.id
        """)
        assert finish(
            cased,
            Oracle(filters={"d": {"Does this use rg": [True, False, True]}}),
        ).collect().to_pylist() == [
            {"d.id": "d0", "tag": "yes"},
            {"d.id": "d1", "tag": "no"},
            {"d.id": "d2", "tag": "yes"},
        ]


def test_a_vision_model_filters_and_maps_images():
    tables = {
        "pages": pa.table({
            "id": ["p0", "p1", "p2"],
            "image": pa.array(
                [png(256, 320), jpeg(320, 256), png(128, 128)], pa.binary()),
        }),
    }
    with _session("qwen3.5-4b-bf16", tables) as session:
        query = session.sql("""
            SELECT p.id, AI.MAP(p.image, 'Describe page.', 8) AS caption
            FROM pages p
            WHERE AI.IF(PROMPT('Has chart: {0}', p.image))
            ORDER BY p.id
        """)
        oracle = Oracle(
            filters={"p": {"Has chart": [True, False, True]}},
            maps=lambda spec, doc: f"page {doc}",
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    assert rows == [
        {"p.id": "p0", "caption": "page 0"},
        {"p.id": "p2", "caption": "page 2"},
    ]


def test_gemma4_image_tokens_match_the_hugging_face_processor():
    from _quail_native import AUDIO_TOKEN_BASE, IMAGE_TOKEN_BASE
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import (
        Gemma4UnifiedImageProcessor,
        get_aspect_ratio_preserving_size,
    )

    sizes = [(1, 1), (320, 256), (1001, 751), (1920, 1080),
             (279, 1), (280, 1), (1, 1000), (1000, 1)]
    images = [jpeg(width, height) if index == 1 else png(width, height)
              for index, (width, height) in enumerate(sizes)]
    pages = pa.table({"id": [str(i) for i in range(len(images))], "image": images})
    oracle = Oracle(filters=lambda *_: True, check_kv=True)
    with _session("gemma-4-12b-fp8", {"pages": pages}) as session:
        query = session.sql("SELECT p.id FROM pages p "
                            "WHERE AI.IF(PROMPT('Has chart: {0}', p.image))")
        assert finish(query, oracle).count() == len(images)
    processor = Gemma4UnifiedImageProcessor()
    patch = processor.patch_size
    vocab = json.loads((TOKENIZER / "tokenizer.json").read_text())["model"]["vocab"]
    pool = processor.pooling_kernel_size
    for tokens, (width, height) in zip(oracle.documents["p"], sizes, strict=True):
        rows, columns = get_aspect_ratio_preserving_size(
            height, width, patch, processor.max_soft_tokens * pool**2, pool)
        assert len(tokens) == rows * columns // (patch * pool)**2 + 2
        assert (tokens[0], tokens[-1]) == (vocab["<|image>"], vocab["<image|>"])
        assert all(IMAGE_TOKEN_BASE <= token < AUDIO_TOKEN_BASE
                   for token in tokens[1:-1])


@pytest.fixture
def gemma_media():
    tables = {
        "pages": pa.table({"id": ["a", "b", "c"],
                           "image": [png(96, 64), jpeg(64, 96), png(64, 64)]}),
        "clips": pa.table({"id": ["a", "b", "c"],
                           "audio": [wav(0.5), wav(1.0), wav(1.5)]}),
    }
    with _session("gemma-4-12b-fp8", tables) as session:
        yield session


@pytest.mark.parametrize("operation, expected", [
    ("UNION", [("a",), ("b",), ("c",)]), ("INTERSECT", [("b",)]),
])
def test_gemma4_combines_image_and_audio_results(gemma_media, operation, expected):
    query = gemma_media.sql(f"""
        SELECT p.id FROM pages p WHERE AI.IF(PROMPT('Shows a bird? {{0}}', p.image))
        {operation}
        SELECT c.id FROM clips c WHERE AI.IF(PROMPT('Birdsong? {{0}}', c.audio))
        ORDER BY 1
    """)
    oracle = Oracle(filters={"p": {"Shows": [True, True, False]},
                             "c": {"Birdsong": [False, True, True]}})
    assert finish(query, oracle).to_rows() == expected


def test_gemma4_joins_filtered_images_and_audio_on_id(gemma_media):
    query = gemma_media.sql("""
        SELECT p.id FROM pages p JOIN clips c ON p.id = c.id
        WHERE AI.IF(PROMPT('Shows a bird? {0}', p.image))
          AND AI.IF(PROMPT('Birdsong? {0}', c.audio))
    """)
    oracle = Oracle(filters={"p": {"Shows": [True, True, False]},
                             "c": {"Birdsong": [False, True, True]}})
    assert finish(query, oracle).to_rows() == [("b",)]


def test_gemma4_compares_an_image_and_audio_in_one_question(gemma_media):
    from _quail_native import AUDIO_TOKEN_BASE, IMAGE_TOKEN_BASE

    query = gemma_media.sql("""
        SELECT p.id, c.id AS clip_id FROM pages p JOIN clips c
          ON AI.IF(PROMPT('Does {0} show the bird heard in {1}?', p.image, c.audio))
        ORDER BY p.id
    """)
    oracle = Oracle(joins=lambda node, ids: ids["c"] == (ids["p"] + 1) % 3,
                    check_kv=True)
    delegate = oracle_executor(oracle)

    def execute(request):
        tables = request.column_tables()
        assert "__quail_images" in tables["p"].column_names
        assert "__quail_audio" in tables["c"].column_names
        return delegate(request)

    result = query.run(physical_executor=execute)
    assert result.to_rows() == [("a", "b"), ("b", "c"), ("c", "a")]
    for image, audio in zip(oracle.documents["p"], oracle.documents["c"], strict=True):
        assert IMAGE_TOKEN_BASE <= image[1] < AUDIO_TOKEN_BASE <= audio[1]


def test_long_document_exceeding_chunk_budget_prefills_over_passes():
    tables = {
        "reviews": pa.table({
            "id": ["r0", "r1"],
            "body": ["word " * 200, "short review"],
        }),
    }
    with _session("qwen3-4b-fp8", tables) as session:
        query = session.sql(
            "SELECT r.id FROM reviews r "
            "WHERE AI_FILTER(PROMPT('Is {0} long?', r.body)) ORDER BY r.id"
        )
        oracle = Oracle(
            filters={"r": {"long": [True, False]}},
            chunk_tokens=160,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    assert rows == [{"r.id": "r0"}]


def test_sae_features_condition_gate_end_to_end():
    tables = {
        "reviews": pa.table({
            "id": ["r0", "r1", "r2"],
            "body": ["great film", "meh", "bad film"],
        }),
    }
    with _session("qwen3.5-2b-sae-bf16", tables) as session:
        query = session.sql("""
            SELECT r.id,
                   AI.SAE_FEATURES(PROMPT('About? {0}', r.body),
                                   {'pooling': 'last'}) AS feats,
                   AI.SAE_FEATURES(PROMPT('Tone? {0}', r.body),
                                   {'pooling': 'last'}) AS tone_feats
            FROM reviews r
            WHERE AI.SAE_FEATURES(PROMPT('About? {0}', r.body),
                                  {'pooling': 'last'}) IS NOT NULL
            ORDER BY r.id
        """)
        oracle = Oracle(
            features=lambda spec, doc: (
                [{"feature": doc + 1, "strength": 1.5}] if doc != 1 else []
            ),
        )
        rows = finish(query, oracle).collect().to_pylist()
    assert [row["r.id"] for row in rows] == ["r0", "r1", "r2"]


def test_a_join_and_a_classification_fit_a_small_arena():
    tables = {
        "claims": pa.table({
            "id": [f"c{i}" for i in range(10)],
            "claim": [f"Claim {i}: " + "evidence text " * 25 for i in range(10)],
        }),
        "docs": pa.table({
            "id": [f"d{i}" for i in range(4)],
            "body": [f"Doc {i}: " + "context words " * 20 for i in range(4)],
        }),
    }
    with _session("qwen3-4b-fp8", tables) as session:
        query = session.sql("""
            SELECT c.id, d.id AS doc_id,
                   AI.CLASSIFY(PROMPT('Stance of {0}?', c.claim),
                               ARRAY['pro', 'con']) AS stance
            FROM claims c
            JOIN docs d
              ON AI_FILTER(PROMPT('Does {0} match {1}?', c.claim, d.body))
            WHERE AI_FILTER(PROMPT('Is {0} clear?', c.claim))
            ORDER BY c.id, d.id
        """)
        oracle = Oracle(
            filters={"c": {"clear": [i % 2 == 0 for i in range(10)]}},
            joins=lambda node, a: (a["c"] + a["d"]) % 3 == 0,
            labels=lambda spec, ids: "pro" if ids[0] % 4 == 0 else "con",
            arena_pages=64,
            chunk_tokens=512,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    expected = [
        {"c.id": f"c{c}", "doc_id": f"d{d}", "stance": "pro" if c % 4 == 0 else "con"}
        for c in range(0, 10, 2)
        for d in range(4) if (c + d) % 3 == 0
    ]
    assert rows == expected


def test_a_causal_decision_model_filters_classifies_and_scores():
    tables = _shared_corpus(6)
    with _session("onejev-1.6-4b-bf16", tables) as session:
        query = session.sql("""
            SELECT c.id,
                   AI.CLASSIFY(PROMPT('Risk of {0}?', c.body),
                               ARRAY['low', 'high']) AS risk,
                   AI.SCORE(PROMPT('Is {0} fair?', c.body)) AS score
            FROM contracts c
            WHERE AI_FILTER(PROMPT('Is {0} valid?', c.body))
            ORDER BY c.id
        """)
        oracle = Oracle(
            filters={"c": {"valid": [True, False, True, True, False, True]}},
            labels=lambda spec, ids: "high" if ids[0] % 2 else "low",
            scores=lambda spec, ids: 0.8 if ids[0] == 0 else 0.2,
            chunk_tokens=256,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    assert [(row["c.id"], row["risk"]) for row in rows] == [
        ("c0", "low"), ("c2", "low"), ("c3", "high"), ("c5", "high")]
    assert [row["score"] for row in rows] == pytest.approx(
        [0.8, 0.2, 0.2, 0.2], abs=1e-3)


def test_a_dense_sliding_window_model_filters_classifies_and_maps():
    # each contract is about 1,280 tokens; the model's window is 1,024
    tables = _shared_corpus(5, repeats=28)
    with _session("gemma-4-31b-fp8", tables) as session:
        query = session.sql("""
            SELECT c.id,
                   AI.CLASSIFY(PROMPT('Tone of {0}?', c.body),
                               ARRAY['formal', 'formal letter', 'casual'])
                       AS tone,
                   AI.MAP(c.body, 'Name the month.', 8) AS month
            FROM contracts c
            WHERE AI_FILTER(PROMPT('Is {0} signed?', c.body))
            ORDER BY c.id
        """)
        oracle = Oracle(
            filters={"c": {"signed": [True, True, False, True, False]}},
            labels=lambda spec, ids: "formal" if ids[0] == 0 else "casual",
            maps=lambda spec, doc: f"march {doc}",
            arena_pages=160,
            sliding_pages=160,
            chunk_tokens=256,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    assert rows == [
        {"c.id": f"c{c}", "tone": "formal" if c == 0 else "casual",
         "month": f"march {c}"}
        for c in (0, 1, 3)
    ]


def test_a_capped_decision_model_filters_classifies_and_scores():
    tables = _shared_corpus(6)
    with _session("onejev-1.7g-31b-fp8", tables) as session:
        query = session.sql("""
            SELECT c.id,
                   AI.CLASSIFY(PROMPT('Risk of {0}?', c.body),
                               ARRAY['low', 'high']) AS risk,
                   AI.SCORE(PROMPT('Is {0} fair?', c.body)) AS score
            FROM contracts c
            WHERE AI_FILTER(PROMPT('Is {0} valid?', c.body))
            ORDER BY c.id
        """)
        oracle = Oracle(
            filters={"c": {"\n\nQuestion: Is valid?": [
                True, False, True, True, False, True]}},
            labels=lambda spec, ids: "high" if ids[0] % 2 else "low",
            scores=lambda spec, ids: 0.8 if ids[0] == 0 else 0.2,
            arena_pages=160,
            sliding_pages=160,
            chunk_tokens=256,
            check_kv=True,
        )
        rows = finish(query, oracle).collect().to_pylist()
    assert [(row["c.id"], row["risk"]) for row in rows] == [
        ("c0", "low"), ("c2", "low"), ("c3", "high"), ("c5", "high")]
    assert [row["score"] for row in rows] == pytest.approx(
        [0.8, 0.2, 0.2, 0.2], abs=1e-3)


def test_gemma4_refuses_to_copy_text_from_a_document():
    tables = _shared_corpus(2)
    with _session("gemma-4-31b-fp8", tables) as session:
        query = session.sql(
            "SELECT c.id, AI.EXTRACT(c.body, {'end_date': 'End date?'}) AS info "
            "FROM contracts c")
        with pytest.raises(Exception, match="do not keep the document's bytes"):
            finish(query, Oracle())


def test_rtx_4090_runs_fitting_models_and_refuses_unsupported_ones():
    tables = _shared_corpus(3)
    for model in ("qwen3-4b-fp8", "qwen3.5-4b-fp8"):
        with _session(model, tables, device="rtx-4090") as session:
            query = session.sql(
                "SELECT c.id FROM contracts c "
                "WHERE AI_FILTER(PROMPT('Is {0} active?', c.body)) ORDER BY c.id")
            oracle = Oracle(
                filters={"c": {"active": [True, False, True]}},
                chunk_tokens=256,
                check_kv=True,
            )
            rows = finish(query, oracle).collect().to_pylist()
            assert rows == [{"c.id": "c0"}, {"c.id": "c2"}]

    for model, constraint in (
        ("gemma-4-31b-fp8", "flash_attention_4_unsupported"),
        ("qwen3-32b-fp8", "weights_need_more_cards"),
        ("onejev-1.6-9b-bf16", "execution_needs_more_memory"),
    ):
        with _session(model, tables, device="rtx-4090") as session:
            plan = session.sql(
                "SELECT c.id FROM contracts c "
                "WHERE AI_FILTER(PROMPT('Is {0} active?', c.body))").plan()
            assert isinstance(plan, Refusal)
            assert plan.constraint == constraint
