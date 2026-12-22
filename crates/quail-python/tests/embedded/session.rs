use std::sync::Arc;

use datafusion::arrow::array::{RecordBatch, StringArray};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::Result;
use datafusion::datasource::MemTable;
use pyo3::prelude::*;
use pyo3::types::PyModule;

const ENGINE: &std::ffi::CStr = c"
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.api.engine import Engine

session = quail.Session(CONFIG, tokenizer=TOKENIZER)
engine = Engine(session, oracle_executor(Oracle(filters={'r': {'q1:': [1, 0, 1, 1]}})))
";

fn engine() -> Py<PyAny> {
    crate::start_python();
    let tests = crate::root().join("tests");
    Python::attach(|py| {
        py.import("sys")?
            .getattr("path")?
            .call_method1("insert", (0, tests.to_string_lossy().to_string()))?;
        let module = PyModule::from_code(py, ENGINE, c"engine.py", c"engine")?;
        Ok::<_, PyErr>(module.getattr("engine")?.unbind())
    })
    .expect("the test engine")
}

fn reviews() -> Result<MemTable> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("body", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["r0", "r1", "r2", "r3"])),
            Arc::new(StringArray::from(vec![
                "good ending",
                "slow pacing",
                "great cast",
                "weak ending",
            ])),
        ],
    )?;
    MemTable::try_new(schema, vec![vec![batch]])
}

#[test]
fn a_private_table_reuses_its_tokens_until_the_session_closes() -> Result<()> {
    let shared = quail_python::session_with_engine(engine())?;
    let session = shared.new_session();
    let table = session.scanned_table(Arc::new(reviews()?), "id", "reviews");
    session.replace_temporary_table(&"reviews".into(), table)?;
    let tokens = || -> Result<_> {
        let sql = "SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('q1: {0}', r.body))";
        let plans = session.plans(sql, None, &[])?;
        let (_, scans) = plans[0].1.as_ref().expect("a planned region");
        Ok(Arc::downgrade(&scans[0].tokens))
    };
    let first = tokens()?;
    assert!(first.ptr_eq(&tokens()?));
    assert!(first.upgrade().is_some());
    drop(session);
    assert!(first.upgrade().is_none());
    Ok(())
}

#[test]
fn a_rust_program_creates_a_table_from_model_results() -> Result<()> {
    let session = quail_python::session_with_engine(engine())?;
    session.register_table("reviews", Arc::new(reviews()?))?;
    session.sql(
        "CREATE TABLE kept AS SELECT r.id FROM reviews r \
         WHERE AI.IF(PROMPT('q1: {0}', r.body))",
    )?;
    let batches = session.sql("SELECT id FROM kept ORDER BY id")?;
    let ids: Vec<&str> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("string ids")
                .iter()
                .flatten()
        })
        .collect();
    assert_eq!(ids, ["r0", "r2", "r3"]);
    session.sql("DROP TABLE kept")?;
    assert!(session.sql("SELECT * FROM kept").is_err());
    Ok(())
}

const MULTI_OP_ENGINE: &std::ffi::CStr = c"
from helpers.oracle import Oracle, oracle_executor
from helpers.sessions import TOKENIZER

import quail
from quail.api.config import EngineConfig
from quail.api.engine import Engine

config = EngineConfig(model='qwen3-4b-fp8', device='h100-sxm', gpus=2)
session = quail.Session(config, tokenizer=TOKENIZER)
oracle = Oracle(
    filters={
        'r': {'q1:': [1, 0, 1, 1]},
        'a': {'qa:': [1, 1]},
    },
    joins=lambda node, assignment: (assignment['r'] + assignment['a']) % 2 == 0,
    labels=lambda spec, ids: 'positive' if ids[0] % 2 == 0 else 'negative',
    scores=lambda spec, ids: 0.9 if ids[0] == 0 else 0.4,
    maps=lambda spec, doc: ['alpha', 'omega', 'beta', 'gamma'][doc],
    answers=lambda spec, doc: ['ending', None, 'cast', 'ending'][doc],
)
engine = Engine(session, oracle_executor(oracle))
";

fn multi_op_engine() -> Py<PyAny> {
    crate::start_python();
    let tests = crate::root().join("tests");
    Python::attach(|py| {
        py.import("sys")?
            .getattr("path")?
            .call_method1("insert", (0, tests.to_string_lossy().to_string()))?;
        let module = PyModule::from_code(py, MULTI_OP_ENGINE, c"multi.py", c"multi")?;
        Ok::<_, PyErr>(module.getattr("engine")?.unbind())
    })
    .expect("the multi-op engine")
}

fn aspects() -> Result<MemTable> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("aspect", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["a0", "a1"])),
            Arc::new(StringArray::from(vec!["ending", "cast"])),
        ],
    )?;
    MemTable::try_new(schema, vec![vec![batch]])
}

fn strings(batches: &[RecordBatch], column: usize) -> Vec<String> {
    batches
        .iter()
        .flat_map(|batch| {
            let text = cast(batch.column(column), &DataType::Utf8).expect("a text column");
            let text = text
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("strings")
                .clone();
            text.iter()
                .flatten()
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn a_rust_program_runs_multi_gpu_joins_and_ai_columns_end_to_end() -> Result<()> {
    let session = quail_python::session_with_engine(multi_op_engine())?;
    session.register_table("reviews", Arc::new(reviews()?))?;
    session.register_table("aspects", Arc::new(aspects()?))?;
    let batches = session.sql(
        "SELECT r.id, a.id AS aspect_id, \
         AI.CLASSIFY(PROMPT('tone: {0}', r.body), ARRAY['positive', 'negative']) AS tone, \
         AI.SCORE(PROMPT('rank: {0}', r.body)) AS score, \
         AI.MAP(r.body, 'Label.', 8) AS tag, \
         AI.EXTRACT(r.body, {'topic': 'Topic?'}) AS ext \
         FROM reviews r \
         JOIN aspects a ON AI.IF(PROMPT('match {0} {1}', r.body, a.aspect)) \
         WHERE AI.IF(PROMPT('q1: {0}', r.body)) \
           AND AI.IF(PROMPT('qa: {0}', a.aspect)) \
         ORDER BY r.id, a.id",
    )?;
    assert_eq!(strings(&batches, 0), ["r0", "r2", "r3"]);
    assert_eq!(strings(&batches, 1), ["a0", "a0", "a1"]);
    assert_eq!(strings(&batches, 2), ["positive", "positive", "negative"]);
    assert_eq!(strings(&batches, 4), ["alpha", "beta", "gamma"]);

    let topk = session.sql(
        "SELECT r.id, AI.MAP(r.body, 'Label.', 8) AS tag \
         FROM reviews r ORDER BY tag DESC LIMIT 1",
    )?;
    assert_eq!(strings(&topk, 0), ["r1"]);

    let joined_extract = session.sql(
        "SELECT r.id, a.id AS aspect_id \
         FROM reviews r \
         JOIN aspects a \
           ON AI.EXTRACT(r.body, {'topic': 'Topic?'})['topic'] = a.aspect \
         ORDER BY r.id",
    )?;
    let joined_rows: usize = joined_extract.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(joined_rows, 3);

    let none =
        session.sql("SELECT r.id FROM reviews r WHERE AI.SCORE(PROMPT('s {0}', r.body)) > 1.5")?;
    assert_eq!(none.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    assert!(
        session
            .sql("SELECT r.id, AI.SCORE(PROMPT('s {0}', r.body), 0.5) FROM reviews r")
            .is_err()
    );
    assert!(
        session
            .sql("SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('bad {2}', r.body))")
            .is_err()
    );
    Ok(())
}

#[test]
fn a_rust_program_runs_an_ai_filter_over_its_own_table() -> Result<()> {
    let session = quail_python::session_with_engine(engine())?;
    session.register_table("reviews", Arc::new(reviews()?))?;
    let batches =
        session.sql("SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('q1: {0}', r.body))")?;
    let mut ids: Vec<String> = Vec::new();
    for batch in &batches {
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("string ids");
        ids.extend(column.iter().flatten().map(str::to_string));
    }
    ids.sort();
    assert_eq!(ids, ["r0", "r2", "r3"]);
    Ok(())
}
