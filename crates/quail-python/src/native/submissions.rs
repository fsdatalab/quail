use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use quail_server::client::{Polled, Submissions};
use tonic::Status;

type Found = (String, Option<Vec<String>>);

#[pyclass(name = "Submissions", module = "_quail_native", frozen)]
pub(super) struct PySubmissions(Mutex<Option<Arc<Submissions>>>);

impl PySubmissions {
    fn call<T: Send>(
        &self,
        py: Python<'_>,
        call: impl FnOnce(&Submissions) -> Result<T, Status> + Send,
    ) -> PyResult<T> {
        let opened = self.0.lock().expect("the submissions lock").clone();
        let opened = opened.ok_or_else(|| PyValueError::new_err("the session is closed"))?;
        py.detach(move || call(&opened))
            .map_err(|status| PyRuntimeError::new_err(status.message().to_string()))
    }
}

fn found(polled: Polled) -> Found {
    (polled.status, polled.next)
}

#[pymethods]
impl PySubmissions {
    #[new]
    #[pyo3(signature = (endpoint, token=None, roots=None))]
    fn new(endpoint: &str, token: Option<String>, roots: Option<Vec<u8>>) -> PyResult<Self> {
        let opened = Submissions::connect(endpoint, token, roots)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self(Mutex::new(Some(Arc::new(opened)))))
    }

    fn submit(
        &self,
        py: Python<'_>,
        sql: String,
        headers: Vec<(String, String)>,
    ) -> PyResult<Found> {
        self.call(py, |server| server.submit(sql, headers))
            .map(found)
    }

    fn poll(&self, py: Python<'_>, path: Vec<String>) -> PyResult<Found> {
        self.call(py, |server| server.poll(path)).map(found)
    }

    fn cancel(&self, py: Python<'_>, path: Vec<String>) -> PyResult<()> {
        self.call(py, |server| server.cancel(path))
    }

    fn close(&self, py: Python<'_>) {
        let opened = self.0.lock().expect("the submissions lock").take();
        py.detach(move || drop(opened));
    }
}
