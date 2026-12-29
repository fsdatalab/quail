use std::sync::{Arc, mpsc};
use std::time::Duration;

use datafusion::arrow::array::{RecordBatch, StringArray};
use datafusion::common::Result;
use datafusion::datasource::MemTable;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use quail_python::{Executor, Session};

const ENGINE: &std::ffi::CStr = c"
import threading
from quail.specs import QWEN3_4B_FP8

class Engine:
    turn = tuple(QWEN3_4B_FP8.turn)
    layout = QWEN3_4B_FP8.prompt_layout
    rules = None

    def __init__(self):
        self.callers = {}
        self.entered = threading.Event()
        self.release = threading.Event()
        self.active = 0
        self.calls = 0
        self.fail = False

    def mark_caller(self, tag):
        # Foreign Rust threads may get a new Python thread state on each
        # attach, so threading.local does not survive between callbacks.
        self.callers[threading.get_ident()] = tag

    def run_region(self, payload, *_args):
        tag = self.callers[threading.get_ident()]
        assert f'q{tag}:' in payload, 'wrong query caller thread'
        self.active += 1
        try:
            assert self.active == 1, 'overlapping engine calls'
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                assert self.release.wait(5), 'caller was not released'
                if self.fail:
                    raise RuntimeError('first query sentinel')
        finally:
            self.active -= 1
        return None

engine = Engine()
";

const FAILING: &std::ffi::CStr = c"
from quail.specs import QWEN3_4B_FP8

class Engine:
    turn = tuple(QWEN3_4B_FP8.turn)
    layout = QWEN3_4B_FP8.prompt_layout
    rules = None
    calls = 0

    def run_region(self, payload, *_args):
        self.calls += 1
        raise RuntimeError('region sentinel')

engine = Engine()
";

fn engine() -> Py<PyAny> {
    load(ENGINE)
}

fn load(code: &std::ffi::CStr) -> Py<PyAny> {
    crate::start_python();
    Python::attach(|py| {
        PyModule::from_code(py, code, c"caller_engine.py", c"caller_engine")
            .unwrap()
            .getattr("engine")
            .unwrap()
            .unbind()
    })
}

fn session(executor: Arc<Executor>) -> Result<Arc<Session>> {
    let session = Session::with_executor(executor)?;
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(StringArray::from(vec!["r0"])) as _),
        ("body", Arc::new(StringArray::from(vec!["a review"])) as _),
    ])?;
    session.register_table(
        "reviews",
        Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]])?),
    )?;
    Ok(Arc::new(session))
}

#[test]
fn queries_own_their_caller_route_until_success_or_failure() -> Result<()> {
    for shared_session in [true, false] {
        for fail_first in [false, true] {
            let engine = engine();
            Python::attach(|py| engine.bind(py).setattr("fail", fail_first).unwrap());
            let executor = Arc::new(quail_python::executor_with_engine(Python::attach(|py| {
                engine.clone_ref(py)
            }))?);
            let first = session(Arc::clone(&executor))?;
            let second = if shared_session {
                Arc::clone(&first)
            } else {
                session(executor)?
            };
            let (done, finished) = mpsc::channel();
            let (started, starting) = mpsc::channel();
            let run = |session: Arc<Session>, index: usize| {
                let engine = Python::attach(|py| engine.clone_ref(py));
                let done = done.clone();
                let started = started.clone();
                std::thread::spawn(move || {
                    Python::attach(|py| engine.call_method1(py, "mark_caller", (index,)).unwrap());
                    started.send(index).unwrap();
                    let query = format!(
                        "SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('q{index}: {{0}}', r.body))"
                    );
                    let result = session.sql(&query);
                    done.send((index, result)).unwrap();
                })
            };
            let one = run(first, 0);
            assert_eq!(starting.recv_timeout(Duration::from_secs(10)).unwrap(), 0);
            let entered = Python::attach(|py| {
                engine
                    .bind(py)
                    .getattr("entered")
                    .unwrap()
                    .call_method1("wait", (10,))
                    .unwrap()
                    .extract::<bool>()
                    .unwrap()
            });
            assert!(
                entered,
                "first query did not enter engine: {:?}",
                finished.try_recv()
            );
            let two = run(Arc::clone(&second), 1);
            assert_eq!(starting.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
            let early = finished.recv_timeout(Duration::from_millis(100));
            assert!(
                early.is_err(),
                "a query finished while the first held the engine: {early:?}"
            );
            Python::attach(|py| {
                engine
                    .bind(py)
                    .getattr("release")
                    .unwrap()
                    .call_method0("set")
                    .unwrap();
            });
            for _ in 0..2 {
                let (index, result) = finished.recv_timeout(Duration::from_secs(15)).unwrap();
                if index == 0 && fail_first {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("first query sentinel")
                    );
                } else {
                    result?;
                }
            }
            one.join().unwrap();
            two.join().unwrap();
            assert!(second.sql("SELECT * FROM missing_table").is_err());
            Python::attach(|py| engine.call_method1(py, "mark_caller", (2,)).unwrap());
            second.sql("SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('q2: {0}', r.body))")?;
            Python::attach(|py| {
                assert_eq!(
                    engine
                        .bind(py)
                        .getattr("calls")
                        .unwrap()
                        .extract::<usize>()
                        .unwrap(),
                    3
                );
            });
        }
    }
    Ok(())
}

#[test]
fn a_failed_region_fails_the_query_without_running_the_regions_queued_behind_it() -> Result<()> {
    let engine = load(FAILING);
    let executor = Arc::new(quail_python::executor_with_engine(Python::attach(|py| {
        engine.clone_ref(py)
    }))?);
    let session = session(executor)?;
    let error = session
        .sql(
            "SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('first: {0}', r.body)) UNION ALL \
             SELECT r.id FROM reviews r WHERE AI.IF(PROMPT('second: {0}', r.body))",
        )
        .unwrap_err();
    assert!(error.to_string().contains("region sentinel"));
    let calls = Python::attach(|py| engine.bind(py).getattr("calls")?.extract::<usize>());
    assert_eq!(calls.unwrap(), 1);
    Ok(())
}
