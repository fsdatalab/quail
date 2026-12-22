use std::error::Error;

use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::sql::{CommandStatementQuery, ProstMessageExt};
use arrow_flight::{Action, CancelFlightInfoRequest, FlightDescriptor, FlightInfo};
use prost::Message;
use tonic::metadata::{AsciiMetadataKey, AsciiMetadataValue};
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Endpoint};
use tonic::{Request, Status};

type Failure = Box<dyn Error + Send + Sync>;

pub struct Submissions {
    runtime: tokio::runtime::Runtime,
    service: FlightServiceClient<Channel>,
    token: Option<String>,
}

pub struct Polled {
    pub status: String,
    pub next: Option<Vec<String>>,
}

impl Submissions {
    pub fn connect(
        endpoint: &str,
        token: Option<String>,
        roots: Option<Vec<u8>>,
    ) -> Result<Self, Failure> {
        let (scheme, address) = endpoint.split_once("://").unwrap_or(("grpc", endpoint));
        let encrypted = scheme == "grpc+tls";
        let scheme = if encrypted { "https" } else { "http" };
        let mut server = Endpoint::from_shared(format!("{scheme}://{address}"))?;
        if encrypted {
            let tls = ClientTlsConfig::new();
            server = server.tls_config(match roots {
                Some(roots) => tls.ca_certificate(Certificate::from_pem(roots)),
                None => tls.with_native_roots(),
            })?;
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let channel = {
            let _entered = runtime.enter();
            server.connect_lazy()
        };
        Ok(Self {
            runtime,
            service: FlightServiceClient::new(channel)
                .max_decoding_message_size(crate::MAX_MESSAGE_BYTES),
            token,
        })
    }

    fn request<T>(&self, asked: T, headers: Vec<(String, String)>) -> Result<Request<T>, Status> {
        let mut request = Request::new(asked);
        let token = self.token.iter();
        let token = token.map(|token| ("authorization".to_string(), format!("Bearer {token}")));
        for (name, value) in headers.into_iter().chain(token) {
            let refused = |_| Status::invalid_argument(format!("{name} is no call header"));
            let key = AsciiMetadataKey::from_bytes(name.as_bytes()).map_err(refused)?;
            let refused = |_| Status::invalid_argument(format!("{name} is no header value"));
            let value = AsciiMetadataValue::try_from(value).map_err(refused)?;
            request.metadata_mut().insert(key, value);
        }
        Ok(request)
    }

    fn polled(
        &self,
        asked: FlightDescriptor,
        headers: Vec<(String, String)>,
    ) -> Result<Polled, Status> {
        let request = self.request(asked, headers)?;
        let mut service = self.service.clone();
        let found = (self.runtime.block_on(service.poll_flight_info(request)))?.into_inner();
        let status = found.info.unwrap_or_default().app_metadata;
        Ok(Polled {
            status: crate::text(&status, "the status")?,
            next: found.flight_descriptor.map(|next| next.path),
        })
    }

    pub fn submit(&self, sql: String, headers: Vec<(String, String)>) -> Result<Polled, Status> {
        let query = CommandStatementQuery {
            query: sql,
            transaction_id: None,
        };
        let asked = FlightDescriptor::new_cmd(query.as_any().encode_to_vec());
        self.polled(asked, headers)
    }

    pub fn poll(&self, path: Vec<String>) -> Result<Polled, Status> {
        self.polled(FlightDescriptor::new_path(path), Vec::new())
    }

    pub fn cancel(&self, path: Vec<String>) -> Result<(), Status> {
        let info = FlightInfo::new().with_descriptor(FlightDescriptor::new_path(path));
        let asked = CancelFlightInfoRequest::new(info).encode_to_vec();
        let request = self.request(Action::new("CancelFlightInfo", asked), Vec::new())?;
        let mut service = self.service.clone();
        self.runtime.block_on(async {
            let mut answer = service.do_action(request).await?.into_inner();
            while answer.message().await?.is_some() {}
            Ok(())
        })
    }
}
