use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use slatedb::db::Db;
use tokio::runtime::Runtime;
use url::Url;

#[pyclass]
struct SlateKv {
    runtime: Runtime,
    db: Db,
}

fn open_object_store(store_url: &str) -> PyResult<(Arc<dyn ObjectStore>, ObjectPath)> {
    let parsed = Url::parse(store_url)
        .map_err(|err| PyRuntimeError::new_err(format!("invalid object store URL: {err}")))?;
    match parsed.scheme() {
        "file" => {
            let root = PathBuf::from(parsed.path());
            std::fs::create_dir_all(&root).map_err(|err| {
                PyRuntimeError::new_err(format!("failed to create local store dir: {err}"))
            })?;
            let store = LocalFileSystem::new_with_prefix(&root)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            Ok((Arc::new(store), ObjectPath::from("slatedb")))
        }
        other => Err(PyRuntimeError::new_err(format!(
            "unsupported scheme {other:?}; compile with cloud credentials or use file://"
        ))),
    }
}

#[pymethods]
impl SlateKv {
    #[staticmethod]
    fn open(store_url: &str, _cache_dir: &str) -> PyResult<Self> {
        let runtime = Runtime::new()
            .map_err(|err| PyRuntimeError::new_err(format!("tokio init failed: {err}")))?;
        let (store, path) = open_object_store(store_url)?;
        let db = runtime
            .block_on(Db::open(path, store))
            .map_err(|err| PyRuntimeError::new_err(format!("slatedb open failed: {err}")))?;
        Ok(SlateKv { runtime, db })
    }

    fn get<'py>(&self, py: Python<'py>, key: &[u8]) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let found = self
            .runtime
            .block_on(self.db.get(key))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(found.map(|bytes| PyBytes::new(py, &bytes)))
    }

    fn get_many<'py>(
        &self,
        py: Python<'py>,
        keys: Vec<Vec<u8>>,
    ) -> PyResult<HashMap<Vec<u8>, Bound<'py, PyBytes>>> {
        let mut out = HashMap::with_capacity(keys.len());
        for key in keys {
            let found = self
                .runtime
                .block_on(self.db.get(&key))
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            if let Some(bytes) = found {
                out.insert(key, PyBytes::new(py, &bytes));
            }
        }
        Ok(out)
    }

    fn put(&self, key: &[u8], value: &[u8]) -> PyResult<()> {
        self.runtime
            .block_on(self.db.put(key, value))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }

    fn put_many(&self, items: Vec<(Vec<u8>, Vec<u8>)>) -> PyResult<()> {
        for (key, value) in items {
            self.runtime
                .block_on(self.db.put(&key, &value))
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        }
        Ok(())
    }

    fn scan_prefix<'py>(
        &self,
        py: Python<'py>,
        prefix: &[u8],
    ) -> PyResult<Vec<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>> {
        let mut upper = prefix.to_vec();
        if let Some(last) = upper.last_mut() {
            *last = last.saturating_add(1);
        }
        let rows = self
            .runtime
            .block_on(async {
                let mut iter = self.db.scan(prefix.to_vec()..upper).await?;
                let mut collected = Vec::new();
                while let Some(entry) = iter.next().await? {
                    collected.push((entry.key.to_vec(), entry.value.to_vec()));
                }
                Ok::<_, slatedb::SlateDBError>(collected)
            })
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(rows
            .into_iter()
            .map(|(k, v)| (PyBytes::new(py, &k), PyBytes::new(py, &v)))
            .collect())
    }

    fn close(&self) -> PyResult<()> {
        self.runtime
            .block_on(self.db.close())
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

#[pymodule]
fn slatedb_ext(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<SlateKv>()?;
    Ok(())
}
