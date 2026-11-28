//! Tests that the gRPC toolchain works end to end: protoc and the prost and
//! tonic plugins generate a client and a server from echo.proto, and the two
//! talk over a real TCP connection on the loopback interface.

use std::pin::Pin;
use std::time::Duration;

use echo_proto::eistla::testdata::echo::echo_client::EchoClient;
use echo_proto::eistla::testdata::echo::echo_server::{Echo, EchoServer};
use echo_proto::eistla::testdata::echo::{EchoReply, EchoRequest, RepeatRequest};
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tokio_stream::{Stream, StreamExt};
use tonic::transport::{Channel, Server};
use tonic::{Request, Response, Status};

struct EchoService;

type ReplyStream = Pin<Box<dyn Stream<Item = Result<EchoReply, Status>> + Send>>;

#[tonic::async_trait]
impl Echo for EchoService {
    async fn say(&self, request: Request<EchoRequest>) -> Result<Response<EchoReply>, Status> {
        let message = request.into_inner().message;
        Ok(Response::new(EchoReply {
            message,
            sequence: 0,
        }))
    }

    type RepeatStream = ReplyStream;

    async fn repeat(
        &self,
        request: Request<RepeatRequest>,
    ) -> Result<Response<Self::RepeatStream>, Status> {
        let RepeatRequest {
            message,
            repeat,
            interval,
        } = request.into_inner();
        let interval: Duration = interval
            .unwrap_or_default()
            .try_into()
            .map_err(|_| Status::invalid_argument("interval must not be negative"))?;
        let replies = tokio_stream::iter(0..repeat).then(move |sequence| {
            let message = message.clone();
            async move {
                if sequence > 0 {
                    tokio::time::sleep(interval).await;
                }
                Ok(EchoReply { message, sequence })
            }
        });
        Ok(Response::new(Box::pin(replies)))
    }
}

/// Starts a server on an unused loopback port and returns a client for it.
async fn start() -> EchoClient<Channel> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(
        Server::builder()
            .add_service(EchoServer::new(EchoService))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    EchoClient::connect(format!("http://{address}"))
        .await
        .unwrap()
}

#[tokio::test]
async fn unary_call_round_trips() {
    let mut client = start().await;
    let reply = client
        .say(EchoRequest {
            message: "hello".into(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(reply.message, "hello");
}

#[tokio::test]
async fn server_stream_delivers_every_reply_in_order() {
    let mut client = start().await;
    let replies: Vec<EchoReply> = client
        .repeat(RepeatRequest {
            message: "again".into(),
            repeat: 3,
            interval: Some(Duration::from_millis(1).try_into().unwrap()),
        })
        .await
        .unwrap()
        .into_inner()
        .collect::<Result<_, _>>()
        .await
        .unwrap();
    let sequences: Vec<u32> = replies.iter().map(|reply| reply.sequence).collect();
    assert_eq!(sequences, [0, 1, 2]);
    assert!(replies.iter().all(|reply| reply.message == "again"));
}

#[tokio::test]
async fn server_status_reaches_the_client() {
    let mut client = start().await;
    let status = client
        .repeat(RepeatRequest {
            message: "never".into(),
            repeat: 1,
            interval: Some(prost_types::Duration {
                seconds: -1,
                nanos: 0,
            }),
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
}
