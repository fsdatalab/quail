use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use quail::Session;
use tonic::{Request, Status};

use crate::flight_sql::SESSION_HEADER;

const UNUSED: Duration = Duration::from_secs(24 * 60 * 60);

struct Named {
    session: Arc<Session>,
    used: Instant,
}

pub(crate) struct Sessions {
    shared: Arc<Session>,
    named: Mutex<HashMap<String, Named>>,
}

fn name<T>(request: &Request<T>) -> Result<Option<&str>, Status> {
    let sent = request.metadata().get(SESSION_HEADER);
    let name = sent.map(|sent| sent.to_str()).transpose();
    name.map_err(|_| Status::invalid_argument("the session's name is not ASCII text"))
}

impl Sessions {
    pub(crate) fn new(shared: Arc<Session>) -> Self {
        Self {
            shared,
            named: Mutex::default(),
        }
    }

    pub(crate) fn shared(&self) -> Arc<Session> {
        Arc::clone(&self.shared)
    }

    pub(crate) fn of<T>(&self, request: &Request<T>) -> Result<Arc<Session>, Status> {
        let Some(name) = name(request)? else {
            return Ok(self.shared());
        };
        let mut named = self.named.lock().unwrap_or_else(PoisonError::into_inner);
        if !named.contains_key(name) {
            named.retain(|_, held| {
                Arc::strong_count(&held.session) > 1 || held.used.elapsed() < UNUSED
            });
        }
        let held = named.entry(name.to_string()).or_insert_with(|| Named {
            session: Arc::new(self.shared.new_session()),
            used: Instant::now(),
        });
        held.used = Instant::now();
        Ok(Arc::clone(&held.session))
    }

    pub(crate) fn close<T>(&self, request: &Request<T>) -> Result<(), Status> {
        if let Some(name) = name(request)? {
            let mut named = self.named.lock().unwrap_or_else(PoisonError::into_inner);
            named.remove(name);
        }
        Ok(())
    }
}
