//! Generated protobuf and tonic gRPC bindings for `eistla.cluster`.

#[allow(clippy::all, clippy::pedantic, dead_code, unused_imports)]
mod generated {
    include!("generated/eistla_cluster.rs");
}

pub use generated::*;

#[cfg(test)]
mod tests {
    use super::cluster_service_server::SERVICE_NAME;

    #[test]
    fn service_name_matches_eistla_cluster_proto() {
        assert_eq!(SERVICE_NAME, "eistla.cluster.ClusterService");
    }
}
