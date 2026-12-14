//! Stern-Dill owner-partitioned distributed BFS model checker over `tonic` gRPC.
//!
//! Each node owns a partition `(fp128 % num_nodes) as usize` of the 128-bit
//! canonical fingerprint space, holding its deduplication set, unexplored BFS
//! queue shard, and parent map for cross-node shortest counterexample trace
//! reconstruction.

pub mod codec;
pub mod fast_node;
pub mod node;
pub mod proto;
pub mod quiescence;

pub use codec::{CodecError, decode_state, decode_value, encode_state, encode_value};
pub use fast_node::{
    run_fast_cluster, run_fast_cluster_with_listener, run_fast_cluster_with_options,
};
pub use node::{
    ClusterRunOptions, owner_for_fp, run_cluster, run_cluster_with_listener,
    run_cluster_with_options,
};
pub use quiescence::{
    ClusterTotals, NodeSnapshot, QuiescenceDecision, check_two_phase, evaluate_phase1,
    evaluate_phase2,
};
