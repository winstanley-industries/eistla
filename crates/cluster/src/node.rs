//! Stern-Dill owner-partitioned distributed BFS model checker over `tonic` gRPC.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::net::TcpListener as StdTcpListener;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::proto::cluster_service_client::ClusterServiceClient;
use crate::proto::cluster_service_server::{ClusterService, ClusterServiceServer};
use crate::proto::{
    ActionCountEntry, CheckpointLivenessEdge, CheckpointNode, CheckpointShardChunk,
    CoverageActionEntry, DumpEdge, DumpNode, DumpShardChunk, Empty, HandshakeRequest,
    HandshakeResponse, LivenessEdge, LivenessShardChunk, LivenessShardRequest, LivenessVertex,
    NodeEndData, ParentRequest, ParentResponse, QuiescenceProbe, QuiescenceStatus, RegisterEntry,
    SimSummary, StateBatch, StateItem, StreamAck, SyncRegistersRequest, TraceItem, ViolationKind,
    ViolationNotice,
};
use eistla_ir::{
    ActionPropCheck, AtomId, BuiltinSet, CheckOutcome, CheckStats, CompiledSpec, CoverageStats,
    DumpConfig, EvalContext, EvalError, EvalErrorKind, EvalResult, HirExpr, InternTable,
    LazyFuncEvalWireRepr, LazySet, LocalId, ModuleId, OpId, PropertyChecks, RunConfig, RunMode,
    SetPredWireBinding, SetPredWireCallable, SetPredWireView, Span, SpecEvaluator, State, StrId,
    TlcActionInfo, TlcPrintSuppressGuard, TlcRunMeta, TlcRunMetaGuard, TlcScopeGuard,
    TlcScopeState, TlcTraceGuard, TlcTraceProvider, TlcWorkerRegGuard, TraceState, Transition,
    Value, Violation, alpha_normalize_lazy_func_eval_wire_repr, alpha_normalize_set_pred_wire_repr,
    classify_cfg_checks_with_ctx, current_thread_tlc_exit_epoch, current_tlc_run_meta,
    eval_box_action_check, eval_constant_checks, mix_state_rng_seed, tlc_worker_regs_drain,
};
use eistla_runtime::bfs::{
    DumpCollector, action_prop_eval_err_code, build_coverage_stats, check_postcondition,
    eval_action_constraints, eval_all_state_constraints, eval_err_to_violation,
    is_inv_type_err_violation, is_terminal_state, next_eval_err_code, outcome_with_prior,
    record_violation_dedup, violation_dedup_key, write_dump_output,
};
use eistla_runtime::eval::{HirEvaluator, ResolvedSpec, resolve_spec_directives_with_ctx};
use eistla_runtime::liveness::{
    StateGraph, check_liveness_exprs_with_assumptions, check_trace_liveness_exprs_with_assumptions,
};
use eistla_runtime::simulate::{
    SimInitTraceProvider, SimTraceProvider, derive_worker_rngs, innermost_disj_wrapper_action,
    pick_random_next_states, write_simulate_trace_file,
};
use tokio::net::TcpListener as TokioTcpListener;
use tokio::sync::{Notify, mpsc, watch};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::transport::{Channel, Endpoint, Server};
use tonic::{Request, Response, Status, Streaming};

use crate::codec::{
    CodecEvalCtx, check_state_encodable_with_lazy_fallback, decode_state_with_ctx,
    decode_value_with_ctx, encode_state_with_ctx, encode_state_with_ctx_opt, encode_value_with_ctx,
};
use crate::quiescence::{ClusterTotals, NodeSnapshot, QuiescenceDecision, check_two_phase};

pub(crate) const NUM_SHARDS: usize = 64;
pub(crate) const INIT_LABEL: &str = "Initial predicate";

/// Tuning parameters for distributed cluster execution and testing.
#[derive(Clone, Copy, Debug)]
pub struct ClusterRunOptions {
    /// Optional artificial delay inserted before flushing each outgoing gRPC batch.
    pub batch_delay: Duration,
    /// Interval between coordinator two-phase quiescence polls.
    pub quiescence_poll_interval: Duration,
    /// Maximum wait for staggered peer startup during initial `Handshake`.
    pub handshake_timeout: Duration,
}

impl Default for ClusterRunOptions {
    fn default() -> Self {
        Self {
            batch_delay: Duration::ZERO,
            quiescence_poll_interval: Duration::from_millis(2),
            handshake_timeout: Duration::from_secs(30),
        }
    }
}

/// Computes the canonical partition owner for `fp128` across `num_nodes`.
///
/// # Panics
///
/// Panics if `num_nodes == 0`.
#[must_use]
pub fn owner_for_fp(fp128: u128, num_nodes: usize) -> usize {
    assert!(num_nodes > 0, "cluster must contain at least one node");
    let n = u128::try_from(num_nodes).expect("usize fits u128");
    usize::try_from(fp128 % n).expect("modulo result fits usize")
}

pub(crate) fn split_fp128(fp128: u128) -> (u64, u64) {
    let lo = u64::try_from(fp128 & u128::from(u64::MAX)).unwrap_or(0);
    let hi = u64::try_from(fp128 >> 64).unwrap_or(0);
    (lo, hi)
}

pub(crate) fn join_fp128(lo: u64, hi: u64) -> u128 {
    (u128::from(hi) << 64) | u128::from(lo)
}

#[derive(Clone)]
pub(crate) enum InitPlan {
    Op(OpId),
    Expr(HirExpr),
    Empty,
}

#[derive(Clone)]
pub(crate) enum NextPlan {
    Op(OpId),
    OrOps(Vec<OpId>),
    Expr(HirExpr),
    Empty,
}

#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ClusterPlan {
    pub(crate) init: InitPlan,
    pub(crate) next: NextPlan,
    pub(crate) has_next: bool,
    pub(crate) resolved: ResolvedSpec,
    pub(crate) checks: PropertyChecks,
    pub(crate) check_deadlock: bool,
    pub(crate) track_liveness: bool,
    pub(crate) lncheck_default: bool,
    pub(crate) continue_on_error: bool,
    pub(crate) collect_coverage: bool,
    pub(crate) dump_cfg: Option<DumpConfig>,
    pub(crate) dfid_max: Option<usize>,
    pub(crate) checkpoint_dir: Option<std::path::PathBuf>,
    pub(crate) recover_dir: Option<std::path::PathBuf>,
    pub(crate) run_cfg: RunConfig,
    pub(crate) config_hash: u64,
    pub(crate) workers: usize,
    pub(crate) nodes: Vec<String>,
    pub(crate) node_id: usize,
    pub(crate) batch_size: usize,
}

pub(crate) type CoverageActionMap = BTreeMap<String, (Option<String>, u64, u64)>;

#[derive(Clone)]
pub(crate) struct LocalLivenessEdge {
    pub(crate) src_fp128: u128,
    pub(crate) dst_fp128: u128,
    pub(crate) action_label: String,
    pub(crate) concrete_dst: Option<State>,
}

pub(crate) struct ParentEntry {
    pub(crate) parent_fp128: u128,
    pub(crate) parent_node: u32,
    pub(crate) depth: u32,
    pub(crate) action_label: String,
    pub(crate) state: State,
    pub(crate) first_parent_fp128: u128,
    pub(crate) first_parent_node: u32,
    pub(crate) first_is_init: bool,
}

pub(crate) struct PartitionShard {
    pub(crate) visited: HashSet<u128>,
    pub(crate) inv_checking: HashSet<u128>,
    pub(crate) inv_checked: HashSet<u128>,
    pub(crate) parents: HashMap<u128, ParentEntry>,
    pub(crate) remote_visited_only: HashSet<u128>,
    pub(crate) expanded: HashSet<u128>,
    pub(crate) liveness_edges: Vec<LocalLivenessEdge>,
    pub(crate) dump_edges: Vec<(u128, u128, String)>,
    pub(crate) dump_extra_nodes: Vec<(u128, State, bool)>,
    pub(crate) checkpoint_extra_nodes: Vec<(u128, u128, u32, u32, String, State)>,
}

impl PartitionShard {
    fn new() -> Self {
        Self {
            visited: HashSet::new(),
            inv_checking: HashSet::new(),
            inv_checked: HashSet::new(),
            parents: HashMap::new(),
            remote_visited_only: HashSet::new(),
            expanded: HashSet::new(),
            liveness_edges: Vec::new(),
            dump_edges: Vec::new(),
            dump_extra_nodes: Vec::new(),
            checkpoint_extra_nodes: Vec::new(),
        }
    }
}

pub(crate) struct QueuedState {
    pub(crate) fp128: u128,
    pub(crate) depth: u32,
    pub(crate) state: State,
}

pub(crate) struct WorkQueue {
    checked_buckets: BTreeMap<u32, VecDeque<QueuedState>>,
    unchecked_buckets: BTreeMap<u32, VecDeque<QueuedState>>,
    len: usize,
    unchecked_len: usize,
}

impl WorkQueue {
    const fn new() -> Self {
        Self {
            checked_buckets: BTreeMap::new(),
            unchecked_buckets: BTreeMap::new(),
            len: 0,
            unchecked_len: 0,
        }
    }

    fn push(&mut self, item: QueuedState) {
        self.checked_buckets
            .entry(item.depth)
            .or_default()
            .push_back(item);
        self.len += 1;
    }

    fn push_unchecked(&mut self, item: QueuedState) {
        self.unchecked_buckets
            .entry(item.depth)
            .or_default()
            .push_back(item);
        self.len += 1;
        self.unchecked_len += 1;
    }

    fn pop_from(buckets: &mut BTreeMap<u32, VecDeque<QueuedState>>) -> Option<QueuedState> {
        let (&depth, _) = buckets.iter().next()?;
        let item = {
            let bucket = buckets.get_mut(&depth)?;
            bucket.pop_front()
        };
        if buckets.get(&depth).is_some_and(VecDeque::is_empty) {
            buckets.remove(&depth);
        }
        item
    }

    fn pop(&mut self) -> Option<QueuedState> {
        let checked_min = self.checked_buckets.keys().next().copied();
        let unchecked_min = self.unchecked_buckets.keys().next().copied();
        match (checked_min, unchecked_min) {
            (Some(cd), Some(ud)) if ud < cd => {
                let item = Self::pop_from(&mut self.unchecked_buckets)?;
                self.len -= 1;
                self.unchecked_len -= 1;
                Some(item)
            }
            (Some(_), _) => {
                let item = Self::pop_from(&mut self.checked_buckets)?;
                self.len -= 1;
                Some(item)
            }
            (None, Some(_)) => {
                let item = Self::pop_from(&mut self.unchecked_buckets)?;
                self.len -= 1;
                self.unchecked_len -= 1;
                Some(item)
            }
            (None, None) => None,
        }
    }

    fn pop_unchecked(&mut self) -> Option<QueuedState> {
        let item = Self::pop_from(&mut self.unchecked_buckets)?;
        self.len -= 1;
        self.unchecked_len -= 1;
        Some(item)
    }
}

pub(crate) struct OutgoingItem {
    pub(crate) fp128: u128,
    pub(crate) parent_fp128: u128,
    pub(crate) parent_node: u32,
    pub(crate) depth: u32,
    pub(crate) action_label: String,
    pub(crate) encoded_state: Vec<u8>,
    pub(crate) skip_enqueue: bool,
    pub(crate) inv_checked: bool,
    pub(crate) register_updates: Vec<(i64, Vec<u8>)>,
}

pub(crate) struct SharedNodeState {
    pub(crate) num_nodes: usize,
    pub(crate) node_id: usize,
    pub(crate) vocab_hash: u64,
    pub(crate) config_hash: u64,
    pub(crate) intern: InternTable,
    pub(crate) static_str_count: u16,
    pub(crate) static_atom_count: u16,
    pub(crate) spec: Option<Arc<CompiledSpec>>,
    pub(crate) eval_ctx: Option<Arc<dyn EvalContext>>,
    pub(crate) has_invs: bool,
    pub(crate) allow_lazy_state_wire: AtomicBool,
    pub(crate) shards: Vec<(Mutex<PartitionShard>, Condvar)>,
    pub(crate) work_queue: Mutex<WorkQueue>,
    pub(crate) work_cv: Condvar,
    pub(crate) sent_count: AtomicU64,
    pub(crate) recv_count: AtomicU64,
    pub(crate) pending_work: AtomicU64,
    pub(crate) distinct_count: AtomicU64,
    pub(crate) generated_count: AtomicU64,
    pub(crate) checked_count: AtomicU64,
    pub(crate) max_depth: AtomicU32,
    pub(crate) queue_len: AtomicUsize,
    pub(crate) init_generated: AtomicU64,
    pub(crate) init_distinct: AtomicU64,
    pub(crate) exit_requested: AtomicBool,
    pub(crate) exit_broadcast_done: Mutex<bool>,
    pub(crate) aborted: AtomicBool,
    pub(crate) finished: AtomicBool,
    pub(crate) init_ready: AtomicBool,
    pub(crate) reporting_claimed: AtomicBool,
    pub(crate) violation: Mutex<Option<RecordedViolation>>,
    pub(crate) continue_violations: Mutex<(Vec<Violation>, HashSet<String>)>,
    pub(crate) final_totals: Mutex<Option<ClusterTotals>>,
    pub(crate) final_coverage: Mutex<Option<CoverageStats>>,
    pub(crate) fatal_error: Mutex<Option<String>>,
    pub(crate) handshake_error: Mutex<Option<String>>,
    pub(crate) has_pending_registers: AtomicBool,
    pub(crate) pending_registers: Mutex<Vec<(i64, Value)>>,
    pub(crate) collected_registers: Mutex<HashMap<i64, Value>>,
    pub(crate) action_counts: Mutex<CoverageActionMap>,
    pub(crate) concrete_init_states: Mutex<Vec<State>>,
    pub(crate) sim_summaries: Mutex<HashMap<u32, SimSummary>>,
    pub(crate) sim_notify: Notify,
    pub(crate) dump_written: AtomicBool,
    pub(crate) checkpoint_written: AtomicBool,
    pub(crate) init_completed: AtomicBool,
    pub(crate) dfid_mode: AtomicBool,
    pub(crate) in_flight_work_items: AtomicUsize,
    pub(crate) active_stream_batches: AtomicUsize,
    pub(crate) active_peer_writers: AtomicUsize,
    pub(crate) workers_done: AtomicBool,
    pub(crate) recovered_info: Mutex<Option<(u64, usize)>>,
    pub(crate) recovered_dir_used: Mutex<Option<std::path::PathBuf>>,
    pub(crate) hold_server_open: AtomicBool,
    pub(crate) shutdown_tx: watch::Sender<bool>,
    pub(crate) server_shutdown_tx: watch::Sender<bool>,
}

std::thread_local! {
    static LOCAL_VIOLATION_RAISED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn mark_local_violation_raised() {
    LOCAL_VIOLATION_RAISED.with(|c| c.set(true));
}

pub(crate) fn reset_local_violation_raised() {
    LOCAL_VIOLATION_RAISED.with(|c| c.set(false));
}

pub(crate) fn take_local_violation_raised() -> bool {
    LOCAL_VIOLATION_RAISED.with(std::cell::Cell::get)
}

pub(crate) struct InFlightWorkGuard<'a>(pub(crate) &'a SharedNodeState);

impl Drop for InFlightWorkGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight_work_items.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub(crate) struct RecordedViolation {
    pub(crate) local: Option<Violation>,
    pub(crate) notice: ViolationNotice,
}

impl SharedNodeState {
    #[cfg(test)]
    fn new(
        num_nodes: usize,
        node_id: usize,
        vocab_hash: u64,
        intern: InternTable,
        static_str_count: u16,
    ) -> Self {
        Self::with_invs(
            num_nodes,
            node_id,
            vocab_hash,
            intern,
            static_str_count,
            false,
        )
    }

    #[cfg(test)]
    fn with_invs(
        num_nodes: usize,
        node_id: usize,
        vocab_hash: u64,
        intern: InternTable,
        static_str_count: u16,
        has_invs: bool,
    ) -> Self {
        Self::with_context(
            num_nodes,
            node_id,
            vocab_hash,
            0,
            intern,
            static_str_count,
            None,
            None,
            has_invs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_context(
        num_nodes: usize,
        node_id: usize,
        vocab_hash: u64,
        config_hash: u64,
        intern: InternTable,
        static_str_count: u16,
        spec: Option<Arc<CompiledSpec>>,
        eval_ctx: Option<Arc<dyn EvalContext>>,
        has_invs: bool,
    ) -> Self {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push((Mutex::new(PartitionShard::new()), Condvar::new()));
        }
        let (shutdown_tx, _) = watch::channel(false);
        let (server_shutdown_tx, _) = watch::channel(false);
        let static_atom_count = u16::try_from(intern.atom_count()).unwrap_or(u16::MAX);
        Self {
            num_nodes,
            node_id,
            vocab_hash,
            config_hash,
            intern,
            static_str_count,
            static_atom_count,
            spec,
            eval_ctx,
            has_invs,
            allow_lazy_state_wire: AtomicBool::new(false),
            shards,
            work_queue: Mutex::new(WorkQueue::new()),
            work_cv: Condvar::new(),
            sent_count: AtomicU64::new(0),
            recv_count: AtomicU64::new(0),
            // Starts at 1 as a startup guard until handshake + init seeding complete.
            pending_work: AtomicU64::new(1),
            distinct_count: AtomicU64::new(0),
            generated_count: AtomicU64::new(0),
            checked_count: AtomicU64::new(0),
            max_depth: AtomicU32::new(0),
            queue_len: AtomicUsize::new(0),
            init_generated: AtomicU64::new(0),
            init_distinct: AtomicU64::new(0),
            exit_requested: AtomicBool::new(false),
            exit_broadcast_done: Mutex::new(false),
            aborted: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            init_ready: AtomicBool::new(false),
            reporting_claimed: AtomicBool::new(false),
            violation: Mutex::new(None),
            continue_violations: Mutex::new((Vec::new(), HashSet::new())),
            final_totals: Mutex::new(None),
            final_coverage: Mutex::new(None),
            fatal_error: Mutex::new(None),
            handshake_error: Mutex::new(None),
            has_pending_registers: AtomicBool::new(false),
            pending_registers: Mutex::new(Vec::new()),
            collected_registers: Mutex::new(HashMap::new()),
            action_counts: Mutex::new(BTreeMap::new()),
            concrete_init_states: Mutex::new(Vec::new()),
            sim_summaries: Mutex::new(HashMap::new()),
            sim_notify: Notify::new(),
            dump_written: AtomicBool::new(false),
            checkpoint_written: AtomicBool::new(false),
            init_completed: AtomicBool::new(false),
            dfid_mode: AtomicBool::new(false),
            in_flight_work_items: AtomicUsize::new(0),
            active_stream_batches: AtomicUsize::new(0),
            active_peer_writers: AtomicUsize::new(0),
            workers_done: AtomicBool::new(false),
            recovered_info: Mutex::new(None),
            recovered_dir_used: Mutex::new(None),
            hold_server_open: AtomicBool::new(false),
            shutdown_tx,
            server_shutdown_tx,
        }
    }

    pub(crate) fn record_handshake_error(&self, err: String) {
        let mut slot = self
            .handshake_error
            .lock()
            .expect("handshake_error lock poisoned");
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    pub(crate) fn handshake_error(&self) -> Option<String> {
        self.handshake_error
            .lock()
            .expect("handshake_error lock poisoned")
            .clone()
    }

    pub(crate) fn codec_ctx(&self) -> CodecEvalCtx<'_> {
        CodecEvalCtx {
            intern: &self.intern,
            static_str_count: self.static_str_count,
            static_atom_count: self.static_atom_count,
            spec: self.spec.as_ref(),
            eval_ctx: self.eval_ctx.as_ref(),
        }
    }

    pub(crate) fn merge_collected_registers(&self, regs: &[(i64, Value)]) {
        if regs.is_empty() {
            return;
        }
        let mut map = self
            .collected_registers
            .lock()
            .expect("collected_registers lock poisoned");
        for (k, v) in regs {
            map.insert(*k, v.clone());
        }
    }

    pub(crate) fn push_pending_registers(&self, regs: Vec<(i64, Value)>) {
        if regs.is_empty() {
            return;
        }
        self.merge_collected_registers(&regs);
        let mut slot = self
            .pending_registers
            .lock()
            .expect("pending_registers lock poisoned");
        slot.extend(regs);
        self.has_pending_registers.store(true, Ordering::Release);
    }

    pub(crate) fn record_action_generated(&self, name: &str, loc: Option<String>, count: u64) {
        let mut map = self
            .action_counts
            .lock()
            .expect("action_counts lock poisoned");
        let entry = map.entry(name.to_owned()).or_insert_with(|| (loc, 0, 0));
        entry.1 = entry.1.saturating_add(count);
    }

    pub(crate) fn record_action_distinct(&self, name: &str, count: u64) {
        let mut map = self
            .action_counts
            .lock()
            .expect("action_counts lock poisoned");
        let entry = map.entry(name.to_owned()).or_insert_with(|| (None, 0, 0));
        entry.2 = entry.2.saturating_add(count);
    }

    pub(crate) fn has_continue_violation(&self, v: &Violation) -> bool {
        let key = violation_dedup_key(v);
        self.continue_violations
            .lock()
            .expect("continue_violations lock poisoned")
            .1
            .contains(&key)
    }

    pub(crate) fn record_continue_violation(&self, v: Violation) -> bool {
        let mut guard = self
            .continue_violations
            .lock()
            .expect("continue_violations lock poisoned");
        let (list, keys) = &mut *guard;
        record_violation_dedup(list, keys, v)
    }

    pub(crate) fn record_liveness_shard_data(
        &self,
        fp128: u128,
        edges: Vec<LocalLivenessEdge>,
        mark_expanded: bool,
    ) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        if !edges.is_empty() {
            shard.liveness_edges.extend(edges);
        }
        if mark_expanded {
            shard.expanded.insert(fp128);
        }
    }

    pub(crate) fn record_dump_edges(&self, fp128: u128, edges: Vec<(u128, u128, String)>) {
        if edges.is_empty() {
            return;
        }
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.dump_edges.extend(edges);
    }

    pub(crate) fn record_checkpoint_extra_node(
        &self,
        fp128: u128,
        parent_fp128: u128,
        parent_node: u32,
        depth: u32,
        action_label: String,
        state: State,
    ) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.checkpoint_extra_nodes.push((
            fp128,
            parent_fp128,
            parent_node,
            depth,
            action_label,
            state,
        ));
    }

    pub(crate) fn record_dump_node(&self, fp128: u128, state: State, is_init: bool) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.dump_extra_nodes.push((fp128, state, is_init));
    }

    pub(crate) fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    pub(crate) fn subscribe_server_shutdown(&self) -> watch::Receiver<bool> {
        self.server_shutdown_tx.subscribe()
    }

    pub(crate) fn trigger_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        if !self.hold_server_open.load(Ordering::Acquire) {
            let _ = self.server_shutdown_tx.send(true);
        }
    }

    pub(crate) fn trigger_full_shutdown(&self) {
        self.hold_server_open.store(false, Ordering::SeqCst);
        let _ = self.shutdown_tx.send(true);
        let _ = self.server_shutdown_tx.send(true);
    }

    pub(crate) fn has_recorded_violation(&self) -> bool {
        self.violation
            .lock()
            .expect("violation lock poisoned")
            .is_some()
    }

    pub(crate) fn has_any_continue_violation(&self) -> bool {
        !self
            .continue_violations
            .lock()
            .expect("continue_violations lock poisoned")
            .0
            .is_empty()
    }

    pub(crate) fn is_stopped(&self) -> bool {
        self.aborted.load(Ordering::SeqCst) || self.finished.load(Ordering::SeqCst)
    }

    pub(crate) fn is_exit_requested(&self) -> bool {
        self.exit_requested.load(Ordering::SeqCst)
    }

    fn mark_exit_requested(&self) -> bool {
        let newly_set = self
            .exit_requested
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();
        if newly_set {
            self.wake_workers();
        }
        newly_set
    }

    fn wake_workers(&self) {
        let _guard = self.work_queue.lock().expect("work_queue lock poisoned");
        self.work_cv.notify_all();
    }

    fn wake_inv_waiters(&self) {
        for (lock, cv) in &self.shards {
            let _guard = lock.lock().expect("shard lock poisoned");
            cv.notify_all();
        }
    }

    pub(crate) fn mark_aborted(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        self.wake_workers();
        self.wake_inv_waiters();
    }

    pub(crate) fn mark_finished(&self) {
        self.finished.store(true, Ordering::SeqCst);
        self.wake_workers();
        self.wake_inv_waiters();
    }

    pub(crate) fn mark_init_ready(&self) {
        let _guard = self.work_queue.lock().expect("work_queue lock poisoned");
        self.init_ready.store(true, Ordering::Release);
        self.work_cv.notify_all();
    }

    fn record_fatal_error(&self, msg: String) {
        {
            let mut slot = self.fatal_error.lock().expect("fatal_error lock poisoned");
            if slot.is_none() {
                *slot = Some(msg);
            }
        }
        self.mark_aborted();
    }

    pub(crate) fn set_fatal_error(&self, msg: String) {
        self.record_fatal_error(msg);
        self.trigger_shutdown();
    }

    fn record_violation(&self, notice: ViolationNotice) -> bool {
        let stored = {
            let mut slot = self.violation.lock().expect("violation lock poisoned");
            if slot.is_none() {
                *slot = Some(RecordedViolation {
                    local: None,
                    notice,
                });
                true
            } else {
                false
            }
        };
        self.mark_aborted();
        stored
    }

    fn wait_for_init_ready_or_stop(&self) -> bool {
        let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
        while !self.init_ready.load(Ordering::Acquire) {
            if self.is_stopped() {
                return false;
            }
            q = self.work_cv.wait(q).expect("work_cv wait poisoned");
        }
        true
    }

    fn snapshot(&self) -> NodeSnapshot {
        let exit_req = self.is_exit_requested();
        let (pending, queue_left, checked_queue_left) = {
            let q = self.work_queue.lock().expect("work_queue lock poisoned");
            (
                self.pending_work.load(Ordering::SeqCst),
                q.len,
                q.len.saturating_sub(q.unchecked_len),
            )
        };
        let active_workers = if exit_req {
            pending.saturating_sub(u64::try_from(checked_queue_left).unwrap_or(u64::MAX))
        } else {
            pending
        };
        NodeSnapshot {
            node_id: self.node_id,
            sent_count: self.sent_count.load(Ordering::SeqCst),
            recv_count: self.recv_count.load(Ordering::SeqCst),
            active_workers,
            distinct_count: self.distinct_count.load(Ordering::SeqCst),
            generated_count: self.generated_count.load(Ordering::SeqCst),
            max_depth: self.max_depth.load(Ordering::SeqCst),
            aborted: self.aborted.load(Ordering::SeqCst),
            checked_count: self.checked_count.load(Ordering::SeqCst),
            queue_left: u64::try_from(queue_left).unwrap_or(u64::MAX),
            graceful_exit: exit_req,
        }
    }

    #[cfg(test)]
    fn ingest_state(
        &self,
        fp128: u128,
        parent_fp128: u128,
        parent_node: u32,
        depth: u32,
        action_label: String,
        state: State,
    ) -> bool {
        self.ingest_state_with_inv(
            fp128,
            parent_fp128,
            parent_node,
            depth,
            action_label,
            state,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ingest_state_with_inv(
        &self,
        fp128: u128,
        parent_fp128: u128,
        parent_node: u32,
        depth: u32,
        action_label: String,
        state: State,
        item_inv_checked: bool,
    ) -> bool {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let first_is_init = depth == 0 && parent_node == u32::MAX;
        let mark_checked = first_is_init || item_inv_checked;
        let act_key_opt = (depth > 0).then(|| action_key_from_label(&action_label).to_owned());
        let is_new = {
            let (lock, cv) = &self.shards[shard_idx];
            let mut shard = lock.lock().expect("shard lock poisoned");
            if shard.visited.insert(fp128) {
                shard.parents.insert(
                    fp128,
                    ParentEntry {
                        parent_fp128,
                        parent_node,
                        depth,
                        action_label,
                        state: state.clone(),
                        first_parent_fp128: parent_fp128,
                        first_parent_node: parent_node,
                        first_is_init,
                    },
                );
                if mark_checked {
                    shard.inv_checking.insert(fp128);
                    shard.inv_checked.insert(fp128);
                }
                true
            } else {
                // Only shorten parent chain when the exact un-permuted state matches,
                // preserving trace validity under SYMMETRY.
                // Never overwrite first_parent_* fields, which preserve immutable
                // first-visit provenance for pre-exit duplicate detection.
                if let Some(existing) = shard.parents.get_mut(&fp128)
                    && depth < existing.depth
                    && existing.state == state
                {
                    existing.parent_fp128 = parent_fp128;
                    existing.parent_node = parent_node;
                    existing.depth = depth;
                    existing.action_label = action_label;
                }
                if item_inv_checked {
                    shard.inv_checking.insert(fp128);
                    if shard.inv_checked.insert(fp128) {
                        cv.notify_all();
                    }
                }
                false
            }
        };
        if is_new {
            if let Some(act_key) = act_key_opt {
                self.record_action_distinct(&act_key, 1);
            }
            self.max_depth.fetch_max(depth, Ordering::SeqCst);
            self.distinct_count.fetch_add(1, Ordering::SeqCst);
            self.pending_work.fetch_add(1, Ordering::SeqCst);
            let push_unchecked = self.has_invs && !mark_checked && depth > 0;
            {
                let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
                let item = QueuedState {
                    fp128,
                    depth,
                    state,
                };
                if push_unchecked {
                    q.push_unchecked(item);
                } else {
                    q.push(item);
                }
                self.queue_len.store(q.len, Ordering::Relaxed);
            }
            self.work_cv.notify_one();
        }
        is_new
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_local_state(
        &self,
        fp128: u128,
        parent_fp128: u128,
        parent_node: u32,
        depth: u32,
        action_label: String,
        state: State,
        claim_inv: bool,
    ) -> (bool, bool) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let act_key_opt = (depth > 0).then(|| action_key_from_label(&action_label).to_owned());
        let (is_new, needs_inv_check) = {
            let mut shard = self.shards[shard_idx]
                .0
                .lock()
                .expect("shard lock poisoned");
            if shard.visited.insert(fp128) {
                let first_is_init = depth == 0 && parent_node == u32::MAX;
                shard.parents.insert(
                    fp128,
                    ParentEntry {
                        parent_fp128,
                        parent_node,
                        depth,
                        action_label,
                        state,
                        first_parent_fp128: parent_fp128,
                        first_parent_node: parent_node,
                        first_is_init,
                    },
                );
                if first_is_init {
                    shard.inv_checking.insert(fp128);
                    shard.inv_checked.insert(fp128);
                    (true, false)
                } else if claim_inv {
                    shard.inv_checking.insert(fp128);
                    (true, true)
                } else {
                    (true, false)
                }
            } else {
                if let Some(existing) = shard.parents.get_mut(&fp128)
                    && depth < existing.depth
                    && existing.state == state
                {
                    existing.parent_fp128 = parent_fp128;
                    existing.parent_node = parent_node;
                    existing.depth = depth;
                    existing.action_label = action_label;
                }
                let needs_inv = claim_inv && shard.inv_checking.insert(fp128);
                (false, needs_inv)
            }
        };
        if is_new {
            if let Some(act_key) = act_key_opt {
                self.record_action_distinct(&act_key, 1);
            }
            self.max_depth.fetch_max(depth, Ordering::SeqCst);
            self.distinct_count.fetch_add(1, Ordering::SeqCst);
        }
        (is_new, needs_inv_check)
    }

    pub(crate) fn enqueue_local_admitted(&self, fp128: u128, depth: u32, state: State) {
        self.pending_work.fetch_add(1, Ordering::SeqCst);
        {
            let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
            q.push(QueuedState {
                fp128,
                depth,
                state,
            });
            self.queue_len.store(q.len, Ordering::Relaxed);
        }
        self.work_cv.notify_one();
    }

    pub(crate) fn try_claim_inv_check(&self, fp128: u128) -> bool {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.inv_checking.insert(fp128)
    }

    pub(crate) fn mark_inv_checked(&self, fp128: u128) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let (lock, cv) = &self.shards[shard_idx];
        let mut shard = lock.lock().expect("shard lock poisoned");
        shard.inv_checking.insert(fp128);
        shard.inv_checked.insert(fp128);
        cv.notify_all();
    }

    pub(crate) fn wait_for_inv_checked(&self, fp128: u128) -> bool {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let (lock, cv) = &self.shards[shard_idx];
        let mut shard = lock.lock().expect("shard lock poisoned");
        while !shard.inv_checked.contains(&fp128) {
            if self.is_stopped() {
                return false;
            }
            shard = cv.wait(shard).expect("inv_cv wait poisoned");
        }
        true
    }

    fn lookup_parent(&self, fp128: u128) -> Option<(u128, u32, String, State)> {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.parents.get(&fp128).map(|entry| {
            (
                entry.parent_fp128,
                entry.parent_node,
                entry.action_label.clone(),
                entry.state.clone(),
            )
        })
    }

    #[allow(clippy::type_complexity)]
    fn lookup_parent_and_visited(
        &self,
        fp128: u128,
    ) -> (
        bool,
        bool,
        Option<(u128, u32, String, State, u128, u32, bool)>,
    ) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        let in_visited = shard.visited.contains(&fp128);
        let inv_checked = shard.inv_checked.contains(&fp128);
        let parent = shard.parents.get(&fp128).map(|entry| {
            (
                entry.parent_fp128,
                entry.parent_node,
                entry.action_label.clone(),
                entry.state.clone(),
                entry.first_parent_fp128,
                entry.first_parent_node,
                entry.first_is_init,
            )
        });
        (in_visited, inv_checked, parent)
    }

    pub(crate) fn record_remote_visited_only(&self, fp128: u128) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.remote_visited_only.insert(fp128);
    }

    fn was_remote_visited_only_locally(&self, fp128: u128) -> bool {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let shard = self.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        shard.remote_visited_only.contains(&fp128)
    }

    pub(crate) fn pop_work(&self) -> Option<QueuedState> {
        let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
        loop {
            if self.is_stopped() {
                return None;
            }
            if self.init_ready.load(Ordering::Acquire) {
                let popped = if self.is_exit_requested() {
                    q.pop_unchecked()
                } else {
                    q.pop()
                };
                if let Some(item) = popped {
                    self.queue_len.store(q.len, Ordering::Relaxed);
                    return Some(item);
                }
            }
            q = self.work_cv.wait(q).expect("work_cv wait poisoned");
        }
    }

    pub(crate) fn requeue_unexpanded(&self, item: QueuedState) {
        let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
        // Increment pending_work under work_queue lock before pushing so
        // snapshot() always preserves pending_work >= q.len.
        self.pending_work.fetch_add(1, Ordering::SeqCst);
        q.push(item);
        self.queue_len.store(q.len, Ordering::Relaxed);
    }

    pub(crate) fn ingest_visited_only(&self, fp128: u128) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let is_new = {
            let (lock, cv) = &self.shards[shard_idx];
            let mut shard = lock.lock().expect("shard lock poisoned");
            let inserted = shard.visited.insert(fp128);
            if inserted {
                shard.inv_checking.insert(fp128);
                shard.inv_checked.insert(fp128);
                cv.notify_all();
            }
            inserted
        };
        if is_new {
            self.distinct_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ingest_recovered_state(
        &self,
        fp128: u128,
        parent_fp128: u128,
        parent_node: u32,
        depth: u32,
        action_label: String,
        state: State,
    ) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let first_is_init = depth == 0 && parent_node == u32::MAX;
        let act_key_opt = (depth > 0).then(|| action_key_from_label(&action_label).to_owned());
        let is_new = {
            let (lock, cv) = &self.shards[shard_idx];
            let mut shard = lock.lock().expect("shard lock poisoned");
            if shard.visited.insert(fp128) {
                shard.parents.insert(
                    fp128,
                    ParentEntry {
                        parent_fp128,
                        parent_node,
                        depth,
                        action_label,
                        state,
                        first_parent_fp128: parent_fp128,
                        first_parent_node: parent_node,
                        first_is_init,
                    },
                );
                shard.inv_checking.insert(fp128);
                shard.inv_checked.insert(fp128);
                shard.expanded.insert(fp128);
                cv.notify_all();
                true
            } else {
                false
            }
        };
        if is_new {
            if let Some(act_key) = act_key_opt {
                self.record_action_distinct(&act_key, 1);
            }
            self.max_depth.fetch_max(depth, Ordering::SeqCst);
            self.distinct_count.fetch_add(1, Ordering::SeqCst);
            self.checked_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn local_stats(&self, duration_ms: u64) -> CheckStats {
        let queue_left = self
            .work_queue
            .lock()
            .expect("work_queue lock poisoned")
            .len;
        CheckStats {
            states_generated: self.generated_count.load(Ordering::SeqCst),
            distinct_states: self.distinct_count.load(Ordering::SeqCst),
            queue_left,
            max_depth: usize::try_from(self.max_depth.load(Ordering::SeqCst)).unwrap_or(usize::MAX),
            states_checked: self.checked_count.load(Ordering::SeqCst),
            duration_ms,
            ..CheckStats::default()
        }
    }
}

pub(crate) struct ClusterRpcServer {
    pub(crate) shared: Arc<SharedNodeState>,
}

pub(crate) async fn wait_for_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

async fn wait_for_peer_shutdown_or_coord_lost(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
) {
    if shared.is_stopped() {
        return;
    }
    let mut shutdown_rx = shared.subscribe_shutdown();
    if *shutdown_rx.borrow() {
        return;
    }
    let mut coord_opt = peer_clients.first().and_then(Clone::clone);
    let mut consecutive_failures = 0u8;
    loop {
        tokio::select! {
            biased;
            () = wait_for_shutdown(&mut shutdown_rx) => return,
            () = tokio::time::sleep(Duration::from_millis(250)) => {}
        }
        if shared.is_stopped() || *shutdown_rx.borrow() {
            return;
        }
        let Some(ref mut coord) = coord_opt else {
            return;
        };
        let probe = QuiescenceProbe {
            epoch: 0,
            finalize: false,
            ..QuiescenceProbe::default()
        };
        if let Ok(Ok(resp)) =
            tokio::time::timeout(Duration::from_secs(1), coord.query_quiescence(probe)).await
        {
            consecutive_failures = 0;
            let status = resp.into_inner();
            if status.aborted && !status.fatal_error.is_empty() && !shared.is_stopped() {
                shared.record_fatal_error(status.fatal_error);
                return;
            }
        } else {
            if shared.is_stopped() || *shutdown_rx.borrow() {
                return;
            }
            consecutive_failures = consecutive_failures.saturating_add(1);
            if consecutive_failures >= 3 {
                if !shared.is_stopped() && !shared.has_recorded_violation() {
                    shared.record_fatal_error(
                        "Coordinator node 0 disconnected before delivering shutdown".to_owned(),
                    );
                }
                return;
            }
        }
    }
}

impl ClusterRpcServer {
    fn trigger_async_shutdown(&self) {
        let shared = Arc::clone(&self.shared);
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            shared.trigger_shutdown();
        });
    }

    fn trigger_async_full_shutdown(&self) {
        let shared = Arc::clone(&self.shared);
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            shared.trigger_full_shutdown();
        });
    }
}

fn action_key_from_label(label: &str) -> &str {
    let base = label.split(" line ").next().unwrap_or(label).trim();
    if base == "Action" { "Next" } else { base }
}

fn decode_tail_violation_only(
    cctx: &CodecEvalCtx<'_>,
    notice: ViolationNotice,
) -> Result<Violation, String> {
    let trace = decode_trace_items(&notice.tail, cctx)?;
    Ok(violation_from_notice_fields(notice, trace))
}

#[allow(clippy::too_many_lines)]
#[tonic::async_trait]
impl ClusterService for ClusterRpcServer {
    async fn handshake(
        &self,
        request: Request<HandshakeRequest>,
    ) -> Result<Response<HandshakeResponse>, Status> {
        let req = request.into_inner();
        let expected_nodes = u32::try_from(self.shared.num_nodes).unwrap_or(u32::MAX);
        let self_id = u32::try_from(self.shared.node_id).unwrap_or(u32::MAX);

        let mut err = String::new();
        if req.num_nodes != expected_nodes {
            err = format!(
                "num_nodes mismatch: peer sent {}, expected {expected_nodes}",
                req.num_nodes
            );
        } else if req.expected_node_id != self_id {
            err = format!(
                "node_id mismatch: peer expected node {}, actual node is {self_id}",
                req.expected_node_id
            );
        } else if req.node_id >= expected_nodes {
            err = format!("invalid caller node_id {}", req.node_id);
        } else if req.vocab_hash != self.shared.vocab_hash {
            err = format!(
                "vocab_hash mismatch: peer sent 0x{:016x}, local is 0x{:016x}",
                req.vocab_hash, self.shared.vocab_hash
            );
        } else if req.config_hash != self.shared.config_hash {
            err = format!(
                "config_hash mismatch: peer sent 0x{:016x}, local is 0x{:016x}",
                req.config_hash, self.shared.config_hash
            );
        }

        if !err.is_empty() {
            self.shared.record_handshake_error(err.clone());
            let shared_for_shutdown = Arc::clone(&self.shared);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                shared_for_shutdown.trigger_shutdown();
            });
        }

        Ok(Response::new(HandshakeResponse {
            ok: err.is_empty(),
            node_id: self_id,
            num_nodes: expected_nodes,
            vocab_hash: self.shared.vocab_hash,
            error: err,
        }))
    }

    async fn stream_states(
        &self,
        request: Request<Streaming<StateBatch>>,
    ) -> Result<Response<StreamAck>, Status> {
        struct ActiveBatchGuard<'a>(&'a SharedNodeState);
        impl Drop for ActiveBatchGuard<'_> {
            fn drop(&mut self) {
                self.0.active_stream_batches.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let mut stream = request.into_inner();
        let mut shutdown_rx = self.shared.subscribe_shutdown();
        let mut server_shutdown_rx = self.shared.subscribe_server_shutdown();
        let mut batches_acked = 0u64;
        let mut states_acked = 0u64;

        loop {
            let hold_open = self.shared.hold_server_open.load(Ordering::Acquire);
            let batch = if hold_open {
                tokio::select! {
                    biased;
                    () = wait_for_shutdown(&mut server_shutdown_rx) => break,
                    msg = stream.message() => match msg? {
                        Some(batch) => batch,
                        None => break,
                    },
                }
            } else {
                tokio::select! {
                    biased;
                    () = wait_for_shutdown(&mut shutdown_rx) => break,
                    msg = stream.message() => match msg? {
                        Some(batch) => batch,
                        None => break,
                    },
                }
            };
            if self.shared.finished.load(Ordering::SeqCst)
                || (self.shared.is_stopped()
                    && !self.shared.hold_server_open.load(Ordering::Acquire))
            {
                break;
            }
            let item_count = u64::try_from(batch.items.len()).unwrap_or(u64::MAX);
            self.shared
                .active_stream_batches
                .fetch_add(1, Ordering::SeqCst);
            let _batch_guard = ActiveBatchGuard(&self.shared);
            // Guard pending_work BEFORE updating recv_count or finishing the batch.
            self.shared.pending_work.fetch_add(1, Ordering::SeqCst);

            for item in batch.items {
                let fp128 = join_fp128(item.fp128_lo, item.fp128_hi);
                let owner = owner_for_fp(fp128, self.shared.num_nodes);
                if owner != self.shared.node_id {
                    self.shared.pending_work.fetch_sub(1, Ordering::SeqCst);
                    return Err(Status::invalid_argument(format!(
                        "Misrouted state fp=0x{fp128:032x}: owner {owner} != node {}",
                        self.shared.node_id
                    )));
                }
                if !item.register_updates.is_empty() {
                    let cctx = self.shared.codec_ctx();
                    let mut regs = Vec::with_capacity(item.register_updates.len());
                    for reg_entry in &item.register_updates {
                        let val = decode_value_with_ctx(&reg_entry.encoded_value, &cctx).map_err(
                            |e| {
                                self.shared.pending_work.fetch_sub(1, Ordering::SeqCst);
                                Status::invalid_argument(format!(
                                    "Failed to decode incoming register update: {e}"
                                ))
                            },
                        )?;
                        regs.push((reg_entry.reg, val));
                    }
                    self.shared.push_pending_registers(regs);
                }
                if item.skip_enqueue {
                    if item.encoded_state.is_empty() {
                        self.shared.ingest_visited_only(fp128);
                    } else {
                        let cctx = self.shared.codec_ctx();
                        let state = match decode_state_with_ctx(&item.encoded_state, &cctx) {
                            Ok(s) => s,
                            Err(e) => {
                                self.shared.pending_work.fetch_sub(1, Ordering::SeqCst);
                                return Err(Status::invalid_argument(format!(
                                    "Failed to decode recovered state: {e}"
                                )));
                            }
                        };
                        let parent_fp128 = join_fp128(item.parent_fp128_lo, item.parent_fp128_hi);
                        self.shared.ingest_recovered_state(
                            fp128,
                            parent_fp128,
                            item.parent_node,
                            item.depth,
                            item.action_label,
                            state,
                        );
                    }
                    continue;
                }
                let cctx = self.shared.codec_ctx();
                let state = match decode_state_with_ctx(&item.encoded_state, &cctx) {
                    Ok(s) => s,
                    Err(e) => {
                        self.shared.pending_work.fetch_sub(1, Ordering::SeqCst);
                        return Err(Status::invalid_argument(format!(
                            "Failed to decode incoming state: {e}"
                        )));
                    }
                };
                let parent_fp128 = join_fp128(item.parent_fp128_lo, item.parent_fp128_hi);
                self.shared.ingest_state_with_inv(
                    fp128,
                    parent_fp128,
                    item.parent_node,
                    item.depth,
                    item.action_label,
                    state,
                    item.inv_checked,
                );
            }

            self.shared
                .recv_count
                .fetch_add(item_count, Ordering::SeqCst);
            self.shared.pending_work.fetch_sub(1, Ordering::SeqCst);
            batches_acked += 1;
            states_acked += item_count;
        }

        Ok(Response::new(StreamAck {
            batches_acked,
            states_acked,
        }))
    }

    async fn query_quiescence(
        &self,
        request: Request<QuiescenceProbe>,
    ) -> Result<Response<QuiescenceStatus>, Status> {
        let req = request.into_inner();
        let snap = self.shared.snapshot();
        if req.finalize {
            if req.epoch != u64::MAX {
                {
                    let mut totals = self
                        .shared
                        .final_totals
                        .lock()
                        .expect("final_totals lock poisoned");
                    *totals = Some(ClusterTotals {
                        total_sent: snap.sent_count,
                        total_recv: snap.recv_count,
                        distinct_count: req.total_distinct,
                        generated_count: req.total_generated,
                        max_depth: req.max_depth,
                        checked_count: req.total_checked,
                        queue_left: req.total_queue_left,
                    });
                }
                if req.has_coverage {
                    let mut cov_map = BTreeMap::new();
                    for entry in req.coverage {
                        let loc = entry.has_location.then_some(entry.location);
                        cov_map.insert(entry.name, (loc, entry.generated, entry.distinct));
                    }
                    let cov_stats =
                        build_coverage_stats(req.init_generated, req.init_distinct, &cov_map);
                    let mut cov_slot = self
                        .shared
                        .final_coverage
                        .lock()
                        .expect("final_coverage lock poisoned");
                    *cov_slot = Some(cov_stats);
                }
                self.shared.mark_finished();
            }
            self.trigger_async_full_shutdown();
        }
        let fatal_error = self
            .shared
            .fatal_error
            .lock()
            .expect("fatal_error lock poisoned")
            .clone()
            .unwrap_or_default();
        Ok(Response::new(QuiescenceStatus {
            node_id: u32::try_from(snap.node_id).unwrap_or(u32::MAX),
            sent_count: snap.sent_count,
            recv_count: snap.recv_count,
            active_workers: snap.active_workers,
            distinct_count: snap.distinct_count,
            generated_count: snap.generated_count,
            max_depth: snap.max_depth,
            aborted: snap.aborted,
            checked_count: snap.checked_count,
            fatal_error,
            queue_left: snap.queue_left,
            graceful_exit: snap.graceful_exit,
            workers_done: self.shared.workers_done.load(Ordering::SeqCst),
            active_peer_writers: u64::try_from(
                self.shared.active_peer_writers.load(Ordering::SeqCst),
            )
            .unwrap_or(u64::MAX),
            active_stream_batches: u64::try_from(
                self.shared.active_stream_batches.load(Ordering::SeqCst),
            )
            .unwrap_or(u64::MAX),
            in_flight_work_items: u64::try_from(
                self.shared.in_flight_work_items.load(Ordering::SeqCst),
            )
            .unwrap_or(u64::MAX),
        }))
    }

    async fn report_violation(
        &self,
        request: Request<ViolationNotice>,
    ) -> Result<Response<Empty>, Status> {
        let notice = request.into_inner();
        if notice.kind == ViolationKind::Unspecified as i32 {
            let msg = if notice.message.is_empty() {
                format!("Peer node {} aborted with fatal error", notice.origin_node)
            } else {
                notice.message
            };
            self.shared.record_fatal_error(msg);
            self.trigger_async_shutdown();
            return Ok(Response::new(Empty {}));
        }
        if notice.keep_running {
            match decode_tail_violation_only(&self.shared.codec_ctx(), notice) {
                Ok(v) => {
                    let _ = self.shared.record_continue_violation(v);
                }
                Err(msg) => {
                    self.shared.record_fatal_error(msg);
                    self.trigger_async_shutdown();
                }
            }
            return Ok(Response::new(Empty {}));
        }
        if notice.has_stats {
            let mut totals = self
                .shared
                .final_totals
                .lock()
                .expect("final_totals lock poisoned");
            if totals.is_none() {
                *totals = Some(ClusterTotals {
                    total_sent: 0,
                    total_recv: 0,
                    distinct_count: notice.stats_distinct,
                    generated_count: notice.stats_generated,
                    max_depth: notice.stats_max_depth,
                    checked_count: notice.stats_checked,
                    queue_left: notice.stats_queue_left,
                });
            }
        }
        self.shared.record_violation(notice);
        self.trigger_async_shutdown();
        Ok(Response::new(Empty {}))
    }

    async fn fetch_parent(
        &self,
        request: Request<ParentRequest>,
    ) -> Result<Response<ParentResponse>, Status> {
        let req = request.into_inner();
        let fp128 = join_fp128(req.fp128_lo, req.fp128_hi);
        let (in_visited, inv_checked, parent_opt) = self.shared.lookup_parent_and_visited(fp128);
        let Some((
            parent_fp128,
            parent_node,
            action_label,
            state,
            first_parent_fp128,
            first_parent_node,
            first_is_init,
        )) = parent_opt
        else {
            return Ok(Response::new(ParentResponse {
                found: false,
                in_visited,
                inv_checked,
                ..ParentResponse::default()
            }));
        };
        let encoded_state = encode_state_with_ctx(&state, &self.shared.codec_ctx())
            .map_err(|e| Status::internal(e.message()))?;
        let (parent_fp128_lo, parent_fp128_hi) = split_fp128(parent_fp128);
        let (first_parent_fp128_lo, first_parent_fp128_hi) = split_fp128(first_parent_fp128);
        Ok(Response::new(ParentResponse {
            found: true,
            parent_fp128_lo,
            parent_fp128_hi,
            parent_node,
            action_label,
            encoded_state,
            in_visited,
            first_parent_fp128_lo,
            first_parent_fp128_hi,
            first_parent_node,
            first_is_init,
            inv_checked,
        }))
    }

    async fn sync_registers(
        &self,
        request: Request<SyncRegistersRequest>,
    ) -> Result<Response<Empty>, Status> {
        let req = request.into_inner();
        if req.has_recovered {
            let q = usize::try_from(req.recovered_queue).unwrap_or(usize::MAX);
            *self
                .shared
                .recovered_info
                .lock()
                .expect("recovered_info lock poisoned") = Some((req.recovered_examined, q));
        }
        if !req.entries.is_empty() {
            let cctx = self.shared.codec_ctx();
            let mut decoded = Vec::with_capacity(req.entries.len());
            for entry in req.entries {
                let val = decode_value_with_ctx(&entry.encoded_value, &cctx).map_err(|e| {
                    Status::invalid_argument(format!("Failed to decode register: {e}"))
                })?;
                decoded.push((entry.reg, val));
            }
            self.shared.push_pending_registers(decoded);
        }
        if !self.shared.init_ready.load(Ordering::Acquire) {
            self.shared.mark_init_ready();
        }
        Ok(Response::new(Empty {}))
    }

    async fn request_exit(&self, _request: Request<Empty>) -> Result<Response<Empty>, Status> {
        self.shared.mark_exit_requested();
        Ok(Response::new(Empty {}))
    }

    async fn collect_node_end_data(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<NodeEndData>, Status> {
        let cctx = self.shared.codec_ctx();
        let registers = {
            let regs_map = self
                .shared
                .collected_registers
                .lock()
                .expect("collected_registers lock poisoned");
            let mut out = Vec::with_capacity(regs_map.len());
            for (&reg, val) in &*regs_map {
                let encoded_value =
                    encode_value_with_ctx(val, &cctx).map_err(|e| Status::internal(e.message()))?;
                out.push(RegisterEntry { reg, encoded_value });
            }
            out
        };
        let (coverage, action_counts) = {
            let counts = self
                .shared
                .action_counts
                .lock()
                .expect("action_counts lock poisoned");
            let mut cov = Vec::with_capacity(counts.len());
            let mut acts = Vec::with_capacity(counts.len());
            for (name, (loc, generated, distinct)) in &*counts {
                cov.push(CoverageActionEntry {
                    name: name.clone(),
                    has_location: loc.is_some(),
                    location: loc.clone().unwrap_or_default(),
                    generated: *generated,
                    distinct: *distinct,
                });
                acts.push(ActionCountEntry {
                    name: name.clone(),
                    count: i64::try_from(*generated).unwrap_or(i64::MAX),
                });
            }
            (cov, acts)
        };
        Ok(Response::new(NodeEndData {
            node_id: u32::try_from(self.shared.node_id).unwrap_or(u32::MAX),
            registers,
            coverage,
            action_counts,
        }))
    }

    type StreamLivenessShardStream = ReceiverStream<Result<LivenessShardChunk, Status>>;

    async fn stream_liveness_shard(
        &self,
        request: Request<LivenessShardRequest>,
    ) -> Result<Response<Self::StreamLivenessShardStream>, Status> {
        let expanded_only = request.into_inner().expanded_only;
        let shared = Arc::clone(&self.shared);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let drain_deadline = Instant::now() + Duration::from_secs(5);
            while (shared.in_flight_work_items.load(Ordering::SeqCst) > 0
                || shared.active_stream_batches.load(Ordering::SeqCst) > 0)
                && Instant::now() < drain_deadline
            {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let node_id = u32::try_from(shared.node_id).unwrap_or(u32::MAX);
            for (shard_lock, _) in &shared.shards {
                let mut vertices = Vec::new();
                let mut edges = Vec::new();
                let chunk_res: Result<(), Status> = {
                    let part_shard = shard_lock.lock().expect("shard lock poisoned");
                    let cctx = shared.codec_ctx();
                    let mut err_out = Ok(());
                    if expanded_only {
                        for &fp128 in &part_shard.expanded {
                            if let Some(entry) = part_shard.parents.get(&fp128) {
                                match encode_state_with_ctx(&entry.state, &cctx) {
                                    Ok(encoded_state) => {
                                        let (fp128_lo, fp128_hi) = split_fp128(fp128);
                                        vertices.push(LivenessVertex {
                                            fp128_lo,
                                            fp128_hi,
                                            depth: entry.depth,
                                            is_init: entry.first_is_init,
                                            encoded_state,
                                        });
                                    }
                                    Err(e) => {
                                        err_out = Err(Status::internal(e.message()));
                                        break;
                                    }
                                }
                            }
                        }
                    } else {
                        for (&fp128, entry) in &part_shard.parents {
                            match encode_state_with_ctx(&entry.state, &cctx) {
                                Ok(encoded_state) => {
                                    let (fp128_lo, fp128_hi) = split_fp128(fp128);
                                    vertices.push(LivenessVertex {
                                        fp128_lo,
                                        fp128_hi,
                                        depth: entry.depth,
                                        is_init: entry.first_is_init,
                                        encoded_state,
                                    });
                                }
                                Err(e) => {
                                    err_out = Err(Status::internal(e.message()));
                                    break;
                                }
                            }
                        }
                    }
                    if err_out.is_ok() {
                        for edge in &part_shard.liveness_edges {
                            if expanded_only && !part_shard.expanded.contains(&edge.src_fp128) {
                                continue;
                            }
                            let (src_fp128_lo, src_fp128_hi) = split_fp128(edge.src_fp128);
                            let (dst_fp128_lo, dst_fp128_hi) = split_fp128(edge.dst_fp128);
                            let (has_concrete_dst, encoded_concrete_dst) = match &edge.concrete_dst
                            {
                                Some(st) => match encode_state_with_ctx(st, &cctx) {
                                    Ok(bytes) => (true, bytes),
                                    Err(e) => {
                                        err_out = Err(Status::internal(e.message()));
                                        break;
                                    }
                                },
                                None => (false, Vec::new()),
                            };
                            edges.push(LivenessEdge {
                                src_fp128_lo,
                                src_fp128_hi,
                                dst_fp128_lo,
                                dst_fp128_hi,
                                action_label: edge.action_label.clone(),
                                has_concrete_dst,
                                encoded_concrete_dst,
                            });
                        }
                    }
                    err_out
                };
                if let Err(st) = chunk_res {
                    let _ = tx.send(Err(st)).await;
                    return;
                }
                if (!vertices.is_empty() || !edges.is_empty())
                    && tx
                        .send(Ok(LivenessShardChunk {
                            node_id,
                            vertices,
                            edges,
                        }))
                        .await
                        .is_err()
                {
                    return;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    type StreamDumpShardStream = ReceiverStream<Result<DumpShardChunk, Status>>;

    async fn stream_dump_shard(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<Self::StreamDumpShardStream>, Status> {
        let shared = Arc::clone(&self.shared);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let drain_deadline = Instant::now() + Duration::from_secs(5);
            while (shared.in_flight_work_items.load(Ordering::SeqCst) > 0
                || shared.active_stream_batches.load(Ordering::SeqCst) > 0)
                && Instant::now() < drain_deadline
            {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let node_id = u32::try_from(shared.node_id).unwrap_or(u32::MAX);
            for (shard_lock, _) in &shared.shards {
                let mut nodes = Vec::new();
                let mut edges = Vec::new();
                let chunk_res: Result<(), Status> = {
                    let part_shard = shard_lock.lock().expect("shard lock poisoned");
                    let cctx = shared.codec_ctx();
                    let mut err_out = Ok(());
                    let allow_lazy = shared.allow_lazy_state_wire.load(Ordering::Relaxed);
                    for (&fp128, entry) in &part_shard.parents {
                        match encode_state_with_ctx_opt(&entry.state, &cctx, allow_lazy) {
                            Ok(encoded_state) => {
                                let (fp128_lo, fp128_hi) = split_fp128(fp128);
                                nodes.push(DumpNode {
                                    fp128_lo,
                                    fp128_hi,
                                    is_init: entry.first_is_init,
                                    encoded_state,
                                });
                            }
                            Err(e) => {
                                err_out = Err(Status::internal(e.message()));
                                break;
                            }
                        }
                    }
                    if err_out.is_ok() {
                        for (fp128, state, is_init) in &part_shard.dump_extra_nodes {
                            if part_shard.parents.contains_key(fp128) {
                                continue;
                            }
                            match encode_state_with_ctx_opt(state, &cctx, allow_lazy) {
                                Ok(encoded_state) => {
                                    let (fp128_lo, fp128_hi) = split_fp128(*fp128);
                                    nodes.push(DumpNode {
                                        fp128_lo,
                                        fp128_hi,
                                        is_init: *is_init,
                                        encoded_state,
                                    });
                                }
                                Err(e) => {
                                    err_out = Err(Status::internal(e.message()));
                                    break;
                                }
                            }
                        }
                    }
                    if err_out.is_ok() {
                        for (src, dst, lbl) in &part_shard.dump_edges {
                            let (src_fp128_lo, src_fp128_hi) = split_fp128(*src);
                            let (dst_fp128_lo, dst_fp128_hi) = split_fp128(*dst);
                            edges.push(DumpEdge {
                                src_fp128_lo,
                                src_fp128_hi,
                                dst_fp128_lo,
                                dst_fp128_hi,
                                action_label: lbl.clone(),
                            });
                        }
                    }
                    err_out
                };
                if let Err(st) = chunk_res {
                    let _ = tx.send(Err(st)).await;
                    return;
                }
                if (!nodes.is_empty() || !edges.is_empty())
                    && tx
                        .send(Ok(DumpShardChunk {
                            node_id,
                            nodes,
                            edges,
                        }))
                        .await
                        .is_err()
                {
                    return;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    type StreamCheckpointShardStream = ReceiverStream<Result<CheckpointShardChunk, Status>>;

    async fn stream_checkpoint_shard(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<Self::StreamCheckpointShardStream>, Status> {
        let shared = Arc::clone(&self.shared);
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let drain_deadline = Instant::now() + Duration::from_secs(5);
            while (shared.in_flight_work_items.load(Ordering::SeqCst) > 0
                || shared.active_stream_batches.load(Ordering::SeqCst) > 0)
                && Instant::now() < drain_deadline
            {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let node_id = u32::try_from(shared.node_id).unwrap_or(u32::MAX);
            let frontier_fps: HashSet<u128> = {
                let q = shared.work_queue.lock().expect("work_queue lock poisoned");
                q.checked_buckets
                    .values()
                    .chain(q.unchecked_buckets.values())
                    .flat_map(|dq| dq.iter().map(|item| item.fp128))
                    .collect()
            };
            let allow_lazy = shared.allow_lazy_state_wire.load(Ordering::Relaxed);
            for (shard_lock, _) in &shared.shards {
                let mut nodes = Vec::new();
                let mut liveness_edges = Vec::new();
                let mut extra_fps_lo = Vec::new();
                let mut extra_fps_hi = Vec::new();
                let chunk_res: Result<(), Status> = {
                    let part_shard = shard_lock.lock().expect("shard lock poisoned");
                    let cctx = shared.codec_ctx();
                    let mut err_out = Ok(());
                    for (&fp128, entry) in &part_shard.parents {
                        match encode_state_with_ctx_opt(&entry.state, &cctx, allow_lazy) {
                            Ok(encoded_state) => {
                                let (fp128_lo, fp128_hi) = split_fp128(fp128);
                                let (parent_fp128_lo, parent_fp128_hi) =
                                    split_fp128(entry.parent_fp128);
                                nodes.push(CheckpointNode {
                                    fp128_lo,
                                    fp128_hi,
                                    parent_fp128_lo,
                                    parent_fp128_hi,
                                    parent_node: entry.parent_node,
                                    depth: entry.depth,
                                    action_label: entry.action_label.clone(),
                                    encoded_state,
                                    is_init: entry.first_is_init,
                                    in_frontier: frontier_fps.contains(&fp128),
                                    inv_checked: part_shard.inv_checked.contains(&fp128),
                                });
                            }
                            Err(e) => {
                                err_out = Err(Status::internal(e.message()));
                                break;
                            }
                        }
                    }
                    if err_out.is_ok() {
                        for (fp128, parent_fp128, parent_node, depth, action_label, st) in
                            &part_shard.checkpoint_extra_nodes
                        {
                            if part_shard.parents.contains_key(fp128) {
                                continue;
                            }
                            match encode_state_with_ctx_opt(st, &cctx, allow_lazy) {
                                Ok(encoded_state) => {
                                    let (fp128_lo, fp128_hi) = split_fp128(*fp128);
                                    let (parent_fp128_lo, parent_fp128_hi) =
                                        split_fp128(*parent_fp128);
                                    nodes.push(CheckpointNode {
                                        fp128_lo,
                                        fp128_hi,
                                        parent_fp128_lo,
                                        parent_fp128_hi,
                                        parent_node: *parent_node,
                                        depth: *depth,
                                        action_label: action_label.clone(),
                                        encoded_state,
                                        is_init: false,
                                        in_frontier: false,
                                        inv_checked: true,
                                    });
                                }
                                Err(e) => {
                                    err_out = Err(Status::internal(e.message()));
                                    break;
                                }
                            }
                        }
                    }
                    if err_out.is_ok() {
                        for &fp128 in &part_shard.visited {
                            if !part_shard.parents.contains_key(&fp128) {
                                let (lo, hi) = split_fp128(fp128);
                                extra_fps_lo.push(lo);
                                extra_fps_hi.push(hi);
                            }
                        }
                        for edge in &part_shard.liveness_edges {
                            let (src_fp128_lo, src_fp128_hi) = split_fp128(edge.src_fp128);
                            let (dst_fp128_lo, dst_fp128_hi) = split_fp128(edge.dst_fp128);
                            let (has_concrete_dst, encoded_concrete_dst) = match &edge.concrete_dst
                            {
                                Some(st) => {
                                    match encode_state_with_ctx_opt(st, &cctx, allow_lazy) {
                                        Ok(bytes) => (true, bytes),
                                        Err(e) => {
                                            err_out = Err(Status::internal(e.message()));
                                            break;
                                        }
                                    }
                                }
                                None => (false, Vec::new()),
                            };
                            liveness_edges.push(CheckpointLivenessEdge {
                                src_fp128_lo,
                                src_fp128_hi,
                                dst_fp128_lo,
                                dst_fp128_hi,
                                action_label: edge.action_label.clone(),
                                has_concrete_dst,
                                encoded_concrete_dst,
                            });
                        }
                    }
                    err_out
                };
                if let Err(st) = chunk_res {
                    let _ = tx.send(Err(st)).await;
                    return;
                }
                if (!nodes.is_empty() || !liveness_edges.is_empty() || !extra_fps_lo.is_empty())
                    && tx
                        .send(Ok(CheckpointShardChunk {
                            node_id,
                            nodes,
                            liveness_edges,
                            extra_fps_lo,
                            extra_fps_hi,
                        }))
                        .await
                        .is_err()
                {
                    return;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn report_sim_summary(
        &self,
        request: Request<SimSummary>,
    ) -> Result<Response<Empty>, Status> {
        let summary = request.into_inner();
        {
            let mut map = self
                .shared
                .sim_summaries
                .lock()
                .expect("sim_summaries lock poisoned");
            map.insert(summary.node_id, summary);
        }
        self.shared.sim_notify.notify_waiters();
        Ok(Response::new(Empty {}))
    }
}

/// Runs the distributed Stern-Dill BFS checker over `tonic` gRPC.
///
/// Binds `cfg.cluster.nodes[cfg.cluster.node_id]` and coordinates with all
/// peers using default [`ClusterRunOptions`].
pub fn run_cluster(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
) -> CheckOutcome {
    run_cluster_with_options(eval, ctx, cfg, ClusterRunOptions::default())
}

/// Runs the distributed checker with explicit [`ClusterRunOptions`].
pub fn run_cluster_with_options(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    let Some(cluster_cfg) = cfg.cluster.as_ref() else {
        return CheckOutcome::ConfigError("Missing cluster configuration".to_owned());
    };
    if cluster_cfg.node_id >= cluster_cfg.nodes.len() {
        return CheckOutcome::ConfigError(format!(
            "Invalid cluster node_id {} for {} nodes",
            cluster_cfg.node_id,
            cluster_cfg.nodes.len()
        ));
    }
    let bind_addr = strip_scheme(&cluster_cfg.nodes[cluster_cfg.node_id]);
    let listener = match StdTcpListener::bind(bind_addr) {
        Ok(l) => l,
        Err(e) => {
            return CheckOutcome::ConfigError(format!(
                "Failed to bind cluster listener at {bind_addr}: {e}"
            ));
        }
    };
    run_cluster_with_listener(eval, ctx, cfg, listener, opts)
}

#[derive(Clone)]
pub(crate) struct SnapshotEvalContext {
    intern: InternTable,
    cfg: eistla_ir::CfgFile,
    op_overrides: Vec<OpId>,
    op_skip_args: Vec<usize>,
    bypass_wrappers: Vec<bool>,
    dynamic_let_bypass_seqs: Vec<Option<u32>>,
    op_is_const_flags: Vec<bool>,
    op_is_state_or_const_flags: Vec<bool>,
    has_builtin_overrides: bool,
    op_builtins: Vec<Option<eistla_ir::CfgBuiltinOp>>,
    const_op_overrides: Vec<Option<Value>>,
    op_param_overrides: Vec<Vec<(Vec<Value>, Value)>>,
    const_values: Vec<Option<Value>>,
    const_param_values: Vec<Vec<(Vec<Value>, Value)>>,
    extern_values: Vec<Option<Value>>,
    cached_const_ops: Vec<Option<Value>>,
    perms: Vec<eistla_ir::Perm>,
}

impl SnapshotEvalContext {
    pub(crate) fn from_ctx(spec: &CompiledSpec, ctx: &dyn EvalContext) -> Arc<dyn EvalContext> {
        let num_ops = spec.ops.len();
        let mut op_overrides = Vec::with_capacity(num_ops);
        let mut op_skip_args = Vec::with_capacity(num_ops);
        let mut bypass_wrappers = Vec::with_capacity(num_ops);
        let mut dynamic_let_bypass_seqs = Vec::with_capacity(num_ops);
        let mut op_is_const_flags = Vec::with_capacity(num_ops);
        let mut op_is_state_or_const_flags = Vec::with_capacity(num_ops);
        let mut op_builtins = Vec::with_capacity(num_ops);
        let mut const_op_overrides = Vec::with_capacity(num_ops);
        let mut op_param_overrides = Vec::with_capacity(num_ops);
        let mut cached_const_ops = Vec::with_capacity(num_ops);
        for i in 0..num_ops {
            let op = OpId(u16::try_from(i).unwrap_or(u16::MAX));
            op_overrides.push(ctx.resolve_op(op));
            op_skip_args.push(ctx.override_skip_args(op));
            bypass_wrappers.push(ctx.static_bypass_wrapper_override(op));
            dynamic_let_bypass_seqs.push(ctx.dynamic_let_bypass_seq(op));
            op_is_const_flags.push(ctx.op_is_const(spec, op));
            op_is_state_or_const_flags.push(ctx.op_is_state_or_const(spec, op));
            op_builtins.push(ctx.resolve_op_builtin(op));
            const_op_overrides.push(ctx.const_op_override(op).cloned());
            op_param_overrides.push(
                ctx.op_param_entries(op)
                    .map_or_else(Vec::new, <[_]>::to_vec),
            );
            cached_const_ops.push(ctx.cached_const_op(op).cloned());
        }
        let const_values = (0..spec.constants.len())
            .map(|i| {
                let cid = eistla_ir::ConstId(u16::try_from(i).unwrap_or(u16::MAX));
                ctx.const_value(cid).cloned()
            })
            .collect();
        let const_param_values = (0..spec.constants.len())
            .map(|i| {
                let cid = eistla_ir::ConstId(u16::try_from(i).unwrap_or(u16::MAX));
                ctx.const_param_entries(cid)
                    .map_or_else(Vec::new, <[_]>::to_vec)
            })
            .collect();
        let max_ext = spec
            .extern_modules
            .iter()
            .flat_map(|m| m.symbols.iter().map(|(eid, _, _)| usize::from(eid.0) + 1))
            .max()
            .unwrap_or(0);
        let extern_values = (0..max_ext)
            .map(|i| {
                let eid = eistla_ir::ExternId(u16::try_from(i).unwrap_or(u16::MAX));
                ctx.extern_value(eid).cloned()
            })
            .collect();
        Arc::new(Self {
            intern: ctx.intern().clone(),
            cfg: ctx.cfg().clone(),
            op_overrides,
            op_skip_args,
            bypass_wrappers,
            dynamic_let_bypass_seqs,
            op_is_const_flags,
            op_is_state_or_const_flags,
            has_builtin_overrides: ctx.has_builtin_overrides(),
            op_builtins,
            const_op_overrides,
            op_param_overrides,
            const_values,
            const_param_values,
            extern_values,
            cached_const_ops,
            perms: ctx.symmetry_perms().to_vec(),
        })
    }
}

impl EvalContext for SnapshotEvalContext {
    fn intern(&self) -> &InternTable {
        &self.intern
    }
    fn cfg(&self) -> &eistla_ir::CfgFile {
        &self.cfg
    }
    fn resolve_op(&self, op: OpId) -> OpId {
        self.op_overrides
            .get(usize::from(op.0))
            .copied()
            .unwrap_or(op)
    }
    fn override_skip_args(&self, op: OpId) -> usize {
        self.op_skip_args
            .get(usize::from(op.0))
            .copied()
            .unwrap_or(0)
    }
    fn bypass_wrapper_override(&self, op: OpId) -> bool {
        let idx = usize::from(op.0);
        self.bypass_wrappers.get(idx).copied().unwrap_or(false)
            || self
                .dynamic_let_bypass_seqs
                .get(idx)
                .copied()
                .flatten()
                .is_some_and(|seq| !eistla_ir::is_solver_let_seq_active(seq))
    }
    fn static_bypass_wrapper_override(&self, op: OpId) -> bool {
        self.bypass_wrappers
            .get(usize::from(op.0))
            .copied()
            .unwrap_or(false)
    }
    fn dynamic_let_bypass_seq(&self, op: OpId) -> Option<u32> {
        self.dynamic_let_bypass_seqs
            .get(usize::from(op.0))
            .copied()
            .flatten()
    }
    fn op_is_const(&self, _spec: &CompiledSpec, op: OpId) -> bool {
        self.op_is_const_flags
            .get(usize::from(op.0))
            .copied()
            .unwrap_or(false)
    }
    fn op_is_state_or_const(&self, _spec: &CompiledSpec, op: OpId) -> bool {
        self.op_is_state_or_const_flags
            .get(usize::from(op.0))
            .copied()
            .unwrap_or(true)
    }
    fn has_builtin_overrides(&self) -> bool {
        self.has_builtin_overrides
    }
    fn resolve_op_builtin(&self, op: OpId) -> Option<eistla_ir::CfgBuiltinOp> {
        self.op_builtins.get(usize::from(op.0)).copied().flatten()
    }
    fn const_op_override(&self, op: OpId) -> Option<&Value> {
        self.const_op_overrides
            .get(usize::from(op.0))
            .and_then(Option::as_ref)
    }
    fn const_value(&self, cid: eistla_ir::ConstId) -> Option<&Value> {
        self.const_values
            .get(usize::from(cid.0))
            .and_then(Option::as_ref)
    }
    fn const_param_value(&self, cid: eistla_ir::ConstId, args: &[Value]) -> Option<&Value> {
        self.const_param_values
            .get(usize::from(cid.0))
            .and_then(|entries| {
                entries
                    .iter()
                    .find_map(|(k, v)| (k.as_slice() == args).then_some(v))
            })
    }
    fn has_const_param_values(&self, cid: eistla_ir::ConstId) -> bool {
        self.const_param_values
            .get(usize::from(cid.0))
            .is_some_and(|entries| !entries.is_empty())
    }
    fn const_param_entries(&self, cid: eistla_ir::ConstId) -> Option<&[(Vec<Value>, Value)]> {
        self.const_param_values
            .get(usize::from(cid.0))
            .filter(|entries| !entries.is_empty())
            .map(Vec::as_slice)
    }
    fn op_param_override(&self, op: OpId, args: &[Value]) -> Option<&Value> {
        self.op_param_overrides
            .get(usize::from(op.0))
            .and_then(|entries| {
                entries
                    .iter()
                    .find_map(|(k, v)| (k.as_slice() == args).then_some(v))
            })
    }
    fn op_param_entries(&self, op: OpId) -> Option<&[(Vec<Value>, Value)]> {
        self.op_param_overrides
            .get(usize::from(op.0))
            .filter(|entries| !entries.is_empty())
            .map(Vec::as_slice)
    }
    fn extern_value(&self, eid: eistla_ir::ExternId) -> Option<&Value> {
        self.extern_values
            .get(usize::from(eid.0))
            .and_then(Option::as_ref)
    }
    fn cached_const_op(&self, op: OpId) -> Option<&Value> {
        self.cached_const_ops
            .get(usize::from(op.0))
            .and_then(Option::as_ref)
    }
    fn shared_context(&self) -> Option<Arc<dyn EvalContext>> {
        Some(Arc::new(self.clone()))
    }
    fn symmetry_perms(&self) -> &[eistla_ir::Perm] {
        &self.perms
    }
    fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
        let mut best = state.fingerprint128()?;
        for perm in &self.perms {
            let permuted = State(
                state
                    .0
                    .iter()
                    .map(|v| v.permute(perm))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            best = best.min(permuted.fingerprint128()?);
        }
        Ok(best)
    }
    fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value> {
        items.first().cloned().ok_or_else(|| {
            EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: "RandomElement on empty set".to_owned(),
                },
                span,
            )
        })
    }
}

pub(crate) fn compute_config_hash(
    cfg: &RunConfig,
    cfg_file: &eistla_ir::CfgFile,
    effective_deadlock: bool,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match cfg.mode {
        RunMode::Check => {
            0u8.hash(&mut h);
        }
        RunMode::Simulate { traces, depth } => {
            1u8.hash(&mut h);
            traces.hash(&mut h);
            depth.hash(&mut h);
            cfg.seed.hash(&mut h);
            cfg.aril.hash(&mut h);
        }
    }
    effective_deadlock.hash(&mut h);
    cfg.dfid_max.is_some().hash(&mut h);
    cfg.continue_on_error.hash(&mut h);
    cfg.lncheck.hash(&mut h);
    cfg.use_view.hash(&mut h);
    cfg.coverage_mins.is_some().hash(&mut h);
    cfg.max_set_size.hash(&mut h);
    cfg_file.specification.hash(&mut h);
    cfg_file.init.hash(&mut h);
    cfg_file.next.hash(&mut h);
    cfg_file.invariants.hash(&mut h);
    cfg_file.properties.hash(&mut h);
    cfg_file.constraints.hash(&mut h);
    cfg_file.action_constraints.hash(&mut h);
    cfg_file.view.hash(&mut h);
    cfg_file.alias.hash(&mut h);
    cfg_file.postcondition.hash(&mut h);
    cfg_file.symmetry.hash(&mut h);
    cfg_file.type_constraint.hash(&mut h);
    cfg_file.terminal.hash(&mut h);
    cfg_file.check_deadlock.hash(&mut h);
    cfg_file.constants.len().hash(&mut h);
    for c in &cfg_file.constants {
        match c {
            eistla_ir::ConstBinding::Assign { lhs, value, line } => {
                0u8.hash(&mut h);
                lhs.hash(&mut h);
                format!("{value:?}").hash(&mut h);
                line.hash(&mut h);
            }
            eistla_ir::ConstBinding::Substitute { lhs, rhs, line } => {
                1u8.hash(&mut h);
                lhs.hash(&mut h);
                rhs.hash(&mut h);
                line.hash(&mut h);
            }
            eistla_ir::ConstBinding::ModSubstitute {
                lhs,
                module,
                rhs,
                line,
            } => {
                2u8.hash(&mut h);
                lhs.hash(&mut h);
                module.hash(&mut h);
                rhs.hash(&mut h);
                line.hash(&mut h);
            }
            eistla_ir::ConstBinding::ParamAssign {
                lhs,
                args,
                value,
                line,
            } => {
                3u8.hash(&mut h);
                lhs.hash(&mut h);
                args.len().hash(&mut h);
                for arg in args {
                    format!("{arg:?}").hash(&mut h);
                }
                format!("{value:?}").hash(&mut h);
                line.hash(&mut h);
            }
            eistla_ir::ConstBinding::ModAssign {
                lhs,
                module,
                value,
                line,
            } => {
                4u8.hash(&mut h);
                lhs.hash(&mut h);
                module.hash(&mut h);
                format!("{value:?}").hash(&mut h);
                line.hash(&mut h);
            }
        }
    }
    h.finish()
}

/// Runs the distributed checker using a pre-bound [`std::net::TcpListener`].
///
/// This eliminates TOCTOU ephemeral-port races in multi-node loopback tests.
///
/// # Panics
///
/// Panics if the OS refuses to spawn a cluster runtime or worker thread.
pub fn run_cluster_with_listener(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    if current_tlc_run_meta().is_none_or(|m| m.user_file.is_none())
        && cfg.cluster.as_ref().is_none_or(|c| c.node_id == 0)
        && let Err(msg) = eistla_runtime::bfs::truncate_user_file(cfg)
    {
        return CheckOutcome::ConfigError(msg);
    }
    if let Err(err) = listener.set_nonblocking(true) {
        return CheckOutcome::ConfigError(format!(
            "Failed to configure listener nonblocking: {err}"
        ));
    }
    let plan = match build_cluster_plan(eval, ctx, cfg) {
        Ok(p) => p,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };
    let effective_deadlock = plan.check_deadlock;
    let run_meta = TlcRunMeta::from_run_config(cfg, effective_deadlock);
    let _meta_guard = TlcRunMetaGuard::push(run_meta.clone());
    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());

    if let Some(outcome) = eval_constant_checks(eval, ctx, &plan.checks, 0) {
        return outcome;
    }

    let is_sim = matches!(plan.run_cfg.mode, RunMode::Simulate { .. });
    let dfid_max = plan.dfid_max;
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| {
            let thread_meta = run_meta.clone();
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(s, move || {
                    let _meta_guard = TlcRunMetaGuard::push(thread_meta);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
                    if is_sim {
                        run_simulate_with_runtime(&plan, eval, ctx, listener, opts)
                    } else if let Some(max_d) = dfid_max {
                        run_dfid_with_runtime(&plan, eval, ctx, listener, opts, max_d)
                    } else {
                        run_with_runtime(&plan, eval, ctx, listener, opts)
                    }
                })
                .expect("failed to spawn cluster runtime thread")
                .join()
                .unwrap_or_else(|_| {
                    CheckOutcome::ConfigError("Cluster runtime thread panicked".to_owned())
                })
        })
    } else if is_sim {
        run_simulate_with_runtime(&plan, eval, ctx, listener, opts)
    } else if let Some(max_d) = dfid_max {
        run_dfid_with_runtime(&plan, eval, ctx, listener, opts, max_d)
    } else {
        run_with_runtime(&plan, eval, ctx, listener, opts)
    }
}

pub(crate) fn spawn_cluster_server(
    rt: &tokio::runtime::Runtime,
    shared: &Arc<SharedNodeState>,
    tokio_listener: TokioTcpListener,
) -> tokio::task::JoinHandle<Result<(), tonic::transport::Error>> {
    let server_shared = Arc::clone(shared);
    let mut server_shutdown_rx = server_shared.subscribe_server_shutdown();
    rt.spawn(async move {
        let svc = ClusterServiceServer::new(ClusterRpcServer {
            shared: Arc::clone(&server_shared),
        });
        Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(TcpListenerStream::new(tokio_listener), async move {
                wait_for_shutdown(&mut server_shutdown_rx).await;
            })
            .await
    })
}

#[allow(clippy::too_many_lines)]
fn run_with_runtime(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            return CheckOutcome::ConfigError(format!(
                "Failed to create tokio cluster runtime: {e}"
            ));
        }
    };

    let started = Instant::now();
    let intern = ctx.intern().clone();
    let vocab_hash = intern.vocab_hash();
    let static_str_count = u16::try_from(intern.str_count()).unwrap_or(u16::MAX);
    let has_invs = !plan.checks.invariants.is_empty() || !plan.checks.box_invariants.is_empty();
    let spec_arc = Arc::new(eval.spec().clone());
    let snap_ctx = SnapshotEvalContext::from_ctx(&spec_arc, ctx);
    let shared = Arc::new(SharedNodeState::with_context(
        plan.nodes.len(),
        plan.node_id,
        vocab_hash,
        plan.config_hash,
        intern,
        static_str_count,
        Some(spec_arc),
        Some(snap_ctx),
        has_invs,
    ));
    shared
        .allow_lazy_state_wire
        .store(plan.resolved.view.is_some(), Ordering::Relaxed);

    let tokio_listener = match rt.block_on(async { TokioTcpListener::from_std(listener) }) {
        Ok(l) => l,
        Err(e) => {
            return CheckOutcome::ConfigError(format!("Failed to adopt cluster TCP listener: {e}"));
        }
    };

    if plan.dump_cfg.is_some() || plan.checkpoint_dir.is_some() {
        shared.hold_server_open.store(true, Ordering::SeqCst);
    }

    let server_task = spawn_cluster_server(&rt, &shared, tokio_listener);

    let peer_clients = match rt.block_on(handshake_all_peers(plan, &shared, opts.handshake_timeout))
    {
        Ok(clients) => clients,
        Err(err_msg) => {
            shared.workers_done.store(true, Ordering::SeqCst);
            shared.mark_aborted();
            if shared.hold_server_open.load(Ordering::SeqCst)
                && !shared.finished.load(Ordering::SeqCst)
                && (shared.has_recorded_violation() || shared.has_any_continue_violation())
            {
                shared.trigger_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(30), server_task).await
                });
            } else {
                shared.trigger_full_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(2), server_task).await
                });
            }
            if shared.has_recorded_violation()
                || shared.finished.load(Ordering::SeqCst)
                || shared.has_any_continue_violation()
            {
                return finalize_outcome(&shared, &[], rt.handle(), started);
            }
            return CheckOutcome::ConfigError(err_msg);
        }
    };

    let (outbound_txs, writer_tasks) =
        spawn_peer_writers(&rt, plan, &peer_clients, &shared, opts.batch_delay);

    if plan.node_id == 0 {
        seed_coordinator_init(plan, eval, ctx, &shared, &peer_clients, rt.handle());
    }
    // Release startup guard once handshakes (and node 0 Init seeding) have finished.
    shared.pending_work.fetch_sub(1, Ordering::SeqCst);

    let rt_handle = rt.handle();
    let run_meta = current_tlc_run_meta();
    std::thread::scope(|scope| {
        if plan.node_id == 0 {
            let q_shared = Arc::clone(&shared);
            let q_clients = peer_clients.clone();
            let q_meta = run_meta.clone();
            let poll_interval = opts.quiescence_poll_interval;
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                    let _meta_guard = q_meta.map(TlcRunMetaGuard::push);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
                    rt_handle.block_on(coordinator_quiescence_loop(
                        plan,
                        eval,
                        ctx,
                        q_shared,
                        q_clients,
                        poll_interval,
                        started,
                    ));
                })
                .expect("failed to spawn cluster quiescence thread");
        }
        for _ in 0..plan.workers {
            let w_shared = Arc::clone(&shared);
            let w_txs = &outbound_txs;
            let w_clients = &peer_clients;
            let w_meta = run_meta.clone();
            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                    let _meta_guard = w_meta.map(TlcRunMetaGuard::push);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
                    worker_loop(plan, eval, ctx, &w_shared, w_txs, w_clients, rt_handle);
                })
                .expect("failed to spawn cluster worker thread");
        }
    });

    maybe_broadcast_fatal_error(plan.node_id, &shared, &peer_clients, rt.handle());
    drop(outbound_txs);
    shared.workers_done.store(true, Ordering::SeqCst);
    for wt in writer_tasks {
        let _ = rt.block_on(wt);
    }
    if plan.node_id == 0 {
        let no_fatal = shared
            .fatal_error
            .lock()
            .expect("fatal_error lock poisoned")
            .is_none();
        if plan.dump_cfg.is_some()
            && no_fatal
            && !shared.finished.load(Ordering::SeqCst)
            && !shared.dump_written.load(Ordering::SeqCst)
            && let Err(msg) = rt.block_on(run_cluster_dump_barrier(
                plan,
                eval,
                ctx,
                &shared,
                &peer_clients,
            ))
        {
            eprintln!("Error: {msg}");
            if !shared.has_recorded_violation() {
                shared.set_fatal_error(msg);
            }
        }
        if plan.checkpoint_dir.is_some()
            && !plan.run_cfg.cleanup
            && no_fatal
            && !shared.finished.load(Ordering::SeqCst)
            && !shared.checkpoint_written.load(Ordering::SeqCst)
            && shared.init_completed.load(Ordering::SeqCst)
            && let Err(msg) = rt.block_on(run_cluster_checkpoint_barrier(
                plan,
                eval,
                ctx,
                &shared,
                &peer_clients,
                true,
            ))
        {
            eprintln!("Error: {msg}");
            if !shared.has_recorded_violation() {
                shared.set_fatal_error(msg);
            }
        }
        if shared.hold_server_open.load(Ordering::SeqCst) {
            rt.block_on(async {
                let mut finalizations = tokio::task::JoinSet::new();
                for client_opt in &peer_clients {
                    let Some(mut client) = client_opt.clone() else {
                        continue;
                    };
                    finalizations.spawn(async move {
                        let probe = QuiescenceProbe {
                            epoch: u64::MAX,
                            finalize: true,
                            ..QuiescenceProbe::default()
                        };
                        let _ = tokio::time::timeout(
                            Duration::from_secs(2),
                            client.query_quiescence(probe),
                        )
                        .await;
                    });
                }
                while finalizations.join_next().await.is_some() {}
            });
        }
        shared.trigger_full_shutdown();
        let _ =
            rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });
    } else {
        shared.trigger_shutdown();
        if shared.hold_server_open.load(Ordering::SeqCst) {
            let _ = rt.block_on(async {
                tokio::time::timeout(Duration::from_secs(30), server_task).await
            });
        } else {
            let _ = rt.block_on(async {
                tokio::time::timeout(Duration::from_secs(2), server_task).await
            });
        }
    }

    finalize_outcome(&shared, &peer_clients, rt.handle(), started)
}

pub(crate) fn build_cluster_plan(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
) -> Result<ClusterPlan, String> {
    let Some(cluster_cfg) = cfg.cluster.as_ref() else {
        return Err("Missing cluster configuration".to_owned());
    };
    if cluster_cfg.nodes.is_empty() || cluster_cfg.node_id >= cluster_cfg.nodes.len() {
        return Err("Invalid cluster nodes or node_id".to_owned());
    }

    let checkpoint_dir = cfg.checkpoint_mins.map(|_| {
        let base = cfg
            .metadir
            .clone()
            .unwrap_or_else(|| cfg.work_dir.join("states"));
        let resolved_base = if base.is_relative() {
            cfg.work_dir.join(base)
        } else {
            base
        };
        resolved_base.join(format!("chkpt_{}", std::process::id()))
    });

    let spec = eval.spec();
    let cfg_file = ctx.cfg();
    let resolved = resolve_spec_directives_with_ctx(spec, ctx)?;
    let checks = classify_cfg_checks_with_ctx(spec, cfg_file, ctx)?;

    if resolved.is_assume_only
        && (!checks.invariants.is_empty()
            || !checks.init_checks.is_empty()
            || !checks.box_invariants.is_empty()
            || !checks.action_props.is_empty()
            || !checks.liveness.is_empty())
    {
        return Err("Config file must specify either SPECIFICATION or INIT".to_owned());
    }

    let init = if !resolved.has_init {
        InitPlan::Empty
    } else if let Some(init_op) = resolved.init_op {
        InitPlan::Op(init_op)
    } else {
        InitPlan::Expr(resolved.init_expr.clone())
    };

    let has_next = resolved.next_op.is_some() || resolved.next_expr.is_some();
    let next = if let Some(next_op) = resolved.next_op {
        NextPlan::Op(next_op)
    } else if let Some(ref next_expr) = resolved.next_expr {
        extract_next_plan(ctx, next_expr)
    } else {
        NextPlan::Empty
    };

    let check_deadlock = cfg.check_deadlock && cfg_file.check_deadlock.unwrap_or(true);
    let track_liveness = !checks.liveness_exprs.is_empty();
    let lncheck_default = !cfg.lncheck.eq_ignore_ascii_case("final");
    let config_hash = compute_config_hash(cfg, cfg_file, check_deadlock);

    Ok(ClusterPlan {
        init,
        next,
        has_next,
        resolved,
        checks,
        check_deadlock,
        track_liveness,
        lncheck_default,
        continue_on_error: cfg.continue_on_error,
        collect_coverage: cfg.coverage_mins.is_some(),
        dump_cfg: cfg.dump.clone(),
        dfid_max: cfg.dfid_max,
        checkpoint_dir,
        recover_dir: cfg.recover_dir.clone(),
        run_cfg: cfg.clone(),
        config_hash,
        workers: cfg.workers.max(1),
        nodes: cluster_cfg.nodes.clone(),
        node_id: cluster_cfg.node_id,
        batch_size: cluster_cfg.batch_size.max(1),
    })
}

#[cfg(test)]
fn extract_init_plan(ctx: &dyn EvalContext, expr: &HirExpr) -> InitPlan {
    match expr {
        HirExpr::OpCall { op, args, .. } if args.is_empty() => InitPlan::Op(ctx.resolve_op(*op)),
        _ => InitPlan::Expr(expr.clone()),
    }
}

fn extract_next_plan(ctx: &dyn EvalContext, expr: &HirExpr) -> NextPlan {
    fn collect_or(ctx: &dyn EvalContext, expr: &HirExpr, out: &mut Vec<OpId>) -> bool {
        match expr {
            HirExpr::OpCall { op, args, .. } if args.is_empty() => {
                out.push(ctx.resolve_op(*op));
                true
            }
            HirExpr::Or(items, _) => items.iter().all(|item| collect_or(ctx, item, out)),
            _ => false,
        }
    }

    if let HirExpr::OpCall { op, args, .. } = expr
        && args.is_empty()
    {
        return NextPlan::Op(ctx.resolve_op(*op));
    }
    let mut ops = Vec::new();
    if collect_or(ctx, expr, &mut ops) {
        NextPlan::OrOps(ops)
    } else {
        NextPlan::Expr(expr.clone())
    }
}

pub(crate) fn strip_scheme(addr: &str) -> &str {
    addr.strip_prefix("http://")
        .or_else(|| addr.strip_prefix("https://"))
        .unwrap_or(addr)
}

fn format_endpoint(addr: &str) -> String {
    if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.to_owned()
    } else {
        format!("http://{addr}")
    }
}

pub(crate) async fn handshake_all_peers(
    plan: &ClusterPlan,
    shared: &Arc<SharedNodeState>,
    timeout: Duration,
) -> Result<Vec<Option<ClusterServiceClient<Channel>>>, String> {
    let mut clients = vec![None; plan.nodes.len()];
    if plan.nodes.len() == 1 {
        return Ok(clients);
    }

    let mut handles = tokio::task::JoinSet::new();
    let num_nodes_u32 = u32::try_from(plan.nodes.len()).unwrap_or(u32::MAX);
    let self_id_u32 = u32::try_from(plan.node_id).unwrap_or(u32::MAX);

    for (peer_id, addr) in plan.nodes.iter().enumerate() {
        if peer_id == plan.node_id {
            continue;
        }
        let endpoint_str = format_endpoint(addr);
        let vocab_hash = shared.vocab_hash;
        let config_hash = shared.config_hash;
        let p_shared = Arc::clone(shared);
        handles.spawn(async move {
            connect_and_handshake(
                peer_id,
                endpoint_str,
                num_nodes_u32,
                self_id_u32,
                vocab_hash,
                config_hash,
                timeout,
                p_shared,
            )
            .await
        });
    }

    while let Some(joined) = handles.join_next().await {
        match joined {
            Ok(Ok((peer_id, client))) => {
                clients[peer_id] = Some(client);
            }
            Ok(Err(msg)) => {
                handles.abort_all();
                return Err(msg);
            }
            Err(e) => {
                handles.abort_all();
                return Err(format!("Handshake task failed: {e}"));
            }
        }
    }
    Ok(clients)
}

#[allow(clippy::too_many_arguments)]
async fn connect_and_handshake(
    peer_id: usize,
    endpoint_str: String,
    num_nodes_u32: u32,
    self_id_u32: u32,
    vocab_hash: u64,
    config_hash: u64,
    timeout: Duration,
    shared: Arc<SharedNodeState>,
) -> Result<(usize, ClusterServiceClient<Channel>), String> {
    let endpoint = Endpoint::from_shared(endpoint_str.clone())
        .map_err(|e| format!("Invalid peer URL {endpoint_str}: {e}"))?;
    let deadline = Instant::now() + timeout;
    let mut backoff = Duration::from_millis(10);
    let peer_u32 = u32::try_from(peer_id).unwrap_or(u32::MAX);
    let mut shutdown_rx = shared.subscribe_shutdown();
    let aborted_err = || {
        shared
            .handshake_error()
            .unwrap_or_else(|| "Cluster aborted during handshake".to_owned())
    };

    loop {
        if shared.is_stopped() || *shutdown_rx.borrow() {
            return Err(aborted_err());
        }
        let attempt_budget = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(2));
        if !attempt_budget.is_zero() {
            let conn_attempt = tokio::select! {
                biased;
                () = wait_for_shutdown(&mut shutdown_rx) => {
                    return Err(aborted_err());
                }
                res = tokio::time::timeout(attempt_budget, endpoint.connect()) => res,
            };
            if let Ok(Ok(channel)) = conn_attempt {
                let mut client = ClusterServiceClient::new(channel);
                let req = HandshakeRequest {
                    num_nodes: num_nodes_u32,
                    node_id: self_id_u32,
                    vocab_hash,
                    expected_node_id: peer_u32,
                    config_hash,
                };
                let hs_budget = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_secs(2));
                let hs_attempt = tokio::select! {
                    biased;
                    () = wait_for_shutdown(&mut shutdown_rx) => {
                        return Err(aborted_err());
                    }
                    res = tokio::time::timeout(hs_budget, client.handshake(req)) => res,
                };
                if let Ok(Ok(resp)) = hs_attempt {
                    let r = resp.into_inner();
                    if !r.ok
                        || r.vocab_hash != vocab_hash
                        || r.num_nodes != num_nodes_u32
                        || r.node_id != peer_u32
                    {
                        let reason = if r.error.is_empty() {
                            format!("Handshake rejected by peer {peer_id}")
                        } else {
                            r.error
                        };
                        return Err(reason);
                    }
                    return Ok((peer_id, client));
                }
            }
        }
        if shared.is_stopped() || *shutdown_rx.borrow() {
            return Err(aborted_err());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "Timed out waiting for handshake with peer {peer_id} ({endpoint_str})"
            ));
        }
        let sleep_for = backoff.min(deadline.saturating_duration_since(now));
        tokio::select! {
            biased;
            () = wait_for_shutdown(&mut shutdown_rx) => {
                return Err(aborted_err());
            }
            () = tokio::time::sleep(sleep_for) => {}
        }
        backoff = (backoff * 2).min(Duration::from_millis(100));
    }
}

pub(crate) type OutboundSenderVec = Vec<Option<mpsc::Sender<OutgoingItem>>>;

pub(crate) fn spawn_peer_writers(
    rt: &tokio::runtime::Runtime,
    plan: &ClusterPlan,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    shared: &Arc<SharedNodeState>,
    batch_delay: Duration,
) -> (OutboundSenderVec, Vec<tokio::task::JoinHandle<()>>) {
    let mut txs = vec![None; plan.nodes.len()];
    let mut tasks = Vec::new();
    let chan_cap = (plan.batch_size.saturating_mul(4)).max(256);

    for (peer_id, client_opt) in peer_clients.iter().enumerate() {
        let Some(client) = client_opt.clone() else {
            continue;
        };
        let (tx, rx) = mpsc::channel::<OutgoingItem>(chan_cap);
        txs[peer_id] = Some(tx);
        let w_shared = Arc::clone(shared);
        let batch_size = plan.batch_size;
        let sender_node = u32::try_from(plan.node_id).unwrap_or(u32::MAX);
        shared.active_peer_writers.fetch_add(1, Ordering::SeqCst);
        let handle = rt.spawn(async move {
            peer_writer_loop(
                peer_id,
                sender_node,
                batch_size,
                batch_delay,
                client,
                rx,
                w_shared,
            )
            .await;
        });
        tasks.push(handle);
    }

    (txs, tasks)
}

fn should_flush_on_stop(shared: &SharedNodeState) -> bool {
    shared.hold_server_open.load(Ordering::Acquire) && !shared.finished.load(Ordering::SeqCst)
}

struct ActivePeerWriterGuard<'a>(&'a SharedNodeState);

impl Drop for ActivePeerWriterGuard<'_> {
    fn drop(&mut self) {
        self.0.active_peer_writers.fetch_sub(1, Ordering::SeqCst);
    }
}

#[allow(clippy::too_many_lines)]
async fn peer_writer_loop(
    peer_id: usize,
    sender_node: u32,
    batch_size: usize,
    batch_delay: Duration,
    mut client: ClusterServiceClient<Channel>,
    mut rx: mpsc::Receiver<OutgoingItem>,
    shared: Arc<SharedNodeState>,
) {
    let _writer_guard = ActivePeerWriterGuard(&shared);
    let (batch_tx, batch_rx) = mpsc::channel::<StateBatch>(16);
    let mut stream_fut = tokio::spawn(async move {
        client
            .stream_states(Request::new(ReceiverStream::new(batch_rx)))
            .await
    });
    let mut shutdown_rx = shared.subscribe_shutdown();
    let mut server_shutdown_rx = shared.subscribe_server_shutdown();
    let mut stream_result = None;

    let mut batch_seq = 0u64;
    let mut pending_flush_items: Vec<StateItem> = Vec::new();
    loop {
        let hold_flush = should_flush_on_stop(&shared);
        let first = tokio::select! {
            res = &mut stream_fut => {
                stream_result = Some(res);
                break;
            }
            () = wait_for_shutdown(&mut shutdown_rx), if !hold_flush => break,
            () = wait_for_shutdown(&mut server_shutdown_rx), if hold_flush => break,
            item = rx.recv() => match item {
                Some(v) => v,
                None => break,
            },
        };
        if shared.is_stopped() && !should_flush_on_stop(&shared) {
            break;
        }
        let mut items = Vec::with_capacity(batch_size);
        items.push(to_proto_state_item(first));
        while items.len() < batch_size {
            let Ok(next_item) = rx.try_recv() else {
                break;
            };
            items.push(to_proto_state_item(next_item));
        }
        let hold_flush = should_flush_on_stop(&shared);
        if !batch_delay.is_zero() && !shared.is_stopped() {
            tokio::select! {
                res = &mut stream_fut => {
                    stream_result = Some(res);
                    break;
                }
                () = wait_for_shutdown(&mut shutdown_rx), if !hold_flush => {
                    break;
                }
                () = wait_for_shutdown(&mut server_shutdown_rx), if hold_flush => {
                    if should_flush_on_stop(&shared) {
                        pending_flush_items = items;
                    }
                    break;
                }
                () = tokio::time::sleep(batch_delay) => {}
            }
            if shared.is_stopped() && !should_flush_on_stop(&shared) {
                break;
            }
        }
        let hold_flush = should_flush_on_stop(&shared);
        tokio::select! {
            res = &mut stream_fut => {
                stream_result = Some(res);
                break;
            }
            () = wait_for_shutdown(&mut shutdown_rx), if !hold_flush => {
                break;
            }
            () = wait_for_shutdown(&mut server_shutdown_rx), if hold_flush => {
                if should_flush_on_stop(&shared) {
                    pending_flush_items = items;
                }
                break;
            }
            permit_res = batch_tx.reserve() => {
                let Ok(permit) = permit_res else {
                    break;
                };
                batch_seq += 1;
                permit.send(StateBatch {
                    sender_node,
                    batch_seq,
                    items,
                });
            }
        }
    }

    finish_peer_writer(
        peer_id,
        sender_node,
        batch_size,
        &mut batch_seq,
        &mut pending_flush_items,
        rx,
        batch_tx,
        stream_result,
        stream_fut,
        &mut shutdown_rx,
        &shared,
    )
    .await;
}

#[allow(clippy::too_many_arguments)]
async fn finish_peer_writer(
    peer_id: usize,
    sender_node: u32,
    batch_size: usize,
    batch_seq: &mut u64,
    pending_flush_items: &mut Vec<StateItem>,
    mut rx: mpsc::Receiver<OutgoingItem>,
    batch_tx: mpsc::Sender<StateBatch>,
    stream_result: Option<Result<Result<Response<StreamAck>, Status>, tokio::task::JoinError>>,
    stream_fut: StreamFut,
    shutdown_rx: &mut watch::Receiver<bool>,
    shared: &Arc<SharedNodeState>,
) {
    if stream_result.is_none() && should_flush_on_stop(shared) {
        flush_pending_peer_items(
            sender_node,
            batch_size,
            batch_seq,
            pending_flush_items,
            &mut rx,
            &batch_tx,
        )
        .await;
    }

    drop(batch_tx);
    drop(rx);
    await_peer_writer_stream(peer_id, stream_result, stream_fut, shutdown_rx, shared).await;
}

async fn flush_pending_peer_items(
    sender_node: u32,
    batch_size: usize,
    batch_seq: &mut u64,
    pending_flush_items: &mut Vec<StateItem>,
    rx: &mut mpsc::Receiver<OutgoingItem>,
    batch_tx: &mpsc::Sender<StateBatch>,
) {
    while let Ok(item) = rx.try_recv() {
        pending_flush_items.push(to_proto_state_item(item));
    }
    for chunk in pending_flush_items.chunks(batch_size.max(1)) {
        *batch_seq += 1;
        let batch = StateBatch {
            sender_node,
            batch_seq: *batch_seq,
            items: chunk.to_vec(),
        };
        if tokio::time::timeout(Duration::from_millis(500), batch_tx.send(batch))
            .await
            .is_err()
        {
            break;
        }
    }
}

type StreamFut = tokio::task::JoinHandle<Result<Response<StreamAck>, Status>>;

async fn await_peer_writer_stream(
    peer_id: usize,
    stream_result: Option<Result<Result<Response<StreamAck>, Status>, tokio::task::JoinError>>,
    mut stream_fut: StreamFut,
    shutdown_rx: &mut watch::Receiver<bool>,
    shared: &Arc<SharedNodeState>,
) {
    let final_res = if let Some(res) = stream_result {
        res
    } else if shared.is_stopped() || shared.has_recorded_violation() {
        let drain_timeout = if should_flush_on_stop(shared) {
            Duration::from_secs(10)
        } else {
            Duration::from_secs(2)
        };
        if let Ok(res) = tokio::time::timeout(drain_timeout, &mut stream_fut).await {
            res
        } else {
            stream_fut.abort();
            return;
        }
    } else {
        tokio::select! {
            res = &mut stream_fut => res,
            () = wait_for_shutdown(shutdown_rx) => {
                if let Ok(res) = tokio::time::timeout(Duration::from_secs(2), &mut stream_fut).await {
                    res
                } else {
                    stream_fut.abort();
                    return;
                }
            }
        }
    };
    match final_res {
        Ok(Ok(_)) => {
            if !shared.is_stopped() && !shared.has_recorded_violation() {
                tokio::select! {
                    () = wait_for_shutdown(shutdown_rx) => {}
                    () = tokio::time::sleep(Duration::from_secs(2)) => {}
                }
                if !shared.is_stopped() && !shared.has_recorded_violation() {
                    shared.set_fatal_error(format!(
                        "StreamStates stream to peer {peer_id} closed unexpectedly"
                    ));
                }
            }
        }
        Ok(Err(status)) => {
            if !shared.is_stopped() && !shared.has_recorded_violation() {
                tokio::select! {
                    () = wait_for_shutdown(shutdown_rx) => {}
                    () = tokio::time::sleep(Duration::from_secs(2)) => {}
                }
                if !shared.is_stopped() && !shared.has_recorded_violation() {
                    shared.set_fatal_error(format!(
                        "StreamStates RPC to peer {peer_id} failed: {status}"
                    ));
                }
            }
        }
        Err(join_err) if !shared.is_stopped() && !shared.has_recorded_violation() => {
            shared.set_fatal_error(format!(
                "StreamStates writer task for peer {peer_id} panicked: {join_err}"
            ));
        }
        _ => {}
    }
}

fn to_proto_state_item(item: OutgoingItem) -> StateItem {
    let (fp128_lo, fp128_hi) = split_fp128(item.fp128);
    let (parent_fp128_lo, parent_fp128_hi) = split_fp128(item.parent_fp128);
    let register_updates = item
        .register_updates
        .into_iter()
        .map(|(reg, encoded_value)| RegisterEntry { reg, encoded_value })
        .collect();
    StateItem {
        fp128_lo,
        fp128_hi,
        parent_fp128_lo,
        parent_fp128_hi,
        parent_node: item.parent_node,
        depth: item.depth,
        action_label: item.action_label,
        encoded_state: item.encoded_state,
        skip_enqueue: item.skip_enqueue,
        inv_checked: item.inv_checked,
        register_updates,
    }
}

fn snapshots_to_totals(snapshots: &[NodeSnapshot]) -> ClusterTotals {
    let mut totals = ClusterTotals {
        total_sent: 0,
        total_recv: 0,
        distinct_count: 0,
        generated_count: 0,
        max_depth: 0,
        checked_count: 0,
        queue_left: 0,
    };
    for s in snapshots {
        totals.total_sent = totals.total_sent.saturating_add(s.sent_count);
        totals.total_recv = totals.total_recv.saturating_add(s.recv_count);
        totals.distinct_count = totals.distinct_count.saturating_add(s.distinct_count);
        totals.generated_count = totals.generated_count.saturating_add(s.generated_count);
        totals.max_depth = totals.max_depth.max(s.max_depth);
        totals.checked_count = totals.checked_count.saturating_add(s.checked_count);
        totals.queue_left = totals.queue_left.saturating_add(s.queue_left);
    }
    totals
}

async fn collect_all_node_end_data(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    ctx: &dyn EvalContext,
    totals: &ClusterTotals,
) -> Result<
    (
        BTreeMap<String, (Option<String>, u64, u64)>,
        Vec<CoverageActionEntry>,
        u64,
        u64,
    ),
    String,
> {
    let cctx = shared.codec_ctx();
    let mut merged_regs: HashMap<i64, Value> = HashMap::new();
    let mut cov_map: BTreeMap<String, (Option<String>, u64, u64)> = BTreeMap::new();

    for (peer_id, client_opt) in peer_clients.iter().enumerate() {
        if peer_id == shared.node_id {
            let local_regs = shared
                .collected_registers
                .lock()
                .expect("collected_registers lock poisoned");
            for (&reg, val) in &*local_regs {
                merged_regs.insert(reg, val.clone());
            }
            let local_cov = shared
                .action_counts
                .lock()
                .expect("action_counts lock poisoned");
            for (name, (loc, gen_c, dist_c)) in &*local_cov {
                let entry = cov_map
                    .entry(name.clone())
                    .or_insert_with(|| (loc.clone(), 0, 0));
                if entry.0.is_none() && loc.is_some() {
                    entry.0.clone_from(loc);
                }
                entry.1 = entry.1.saturating_add(*gen_c);
                entry.2 = entry.2.saturating_add(*dist_c);
            }
            continue;
        }
        let mut client = client_opt
            .clone()
            .ok_or_else(|| format!("Missing client for peer {peer_id} in CollectNodeEndData"))?;
        let data = client
            .collect_node_end_data(Empty {})
            .await
            .map_err(|e| format!("CollectNodeEndData RPC to peer {peer_id} failed: {e}"))?
            .into_inner();
        for reg_entry in data.registers {
            let val = decode_value_with_ctx(&reg_entry.encoded_value, &cctx).map_err(|e| {
                format!(
                    "Failed to decode register {} from peer {peer_id}: {e}",
                    reg_entry.reg
                )
            })?;
            merged_regs.insert(reg_entry.reg, val);
        }
        for cov in data.coverage {
            let loc = cov.has_location.then_some(cov.location);
            let entry = cov_map
                .entry(cov.name)
                .or_insert_with(|| (loc.clone(), 0, 0));
            if entry.0.is_none() && loc.is_some() {
                entry.0 = loc;
            }
            entry.1 = entry.1.saturating_add(cov.generated);
            entry.2 = entry.2.saturating_add(cov.distinct);
        }
    }

    if !merged_regs.is_empty() {
        let regs_vec: Vec<(i64, Value)> = merged_regs.into_iter().collect();
        shared.merge_collected_registers(&regs_vec);
        ctx.tlc_registers_restore(&regs_vec);
    }

    if let Some(meta) = current_tlc_run_meta() {
        meta.states_generated
            .store(totals.generated_count, Ordering::Relaxed);
        let action_map: HashMap<String, i64> = cov_map
            .iter()
            .map(|(k, (_, gen_c, _))| (k.clone(), i64::try_from(*gen_c).unwrap_or(i64::MAX)))
            .collect();
        meta.record_actions(&action_map);
    }

    let proto_cov: Vec<CoverageActionEntry> = cov_map
        .iter()
        .map(|(name, (loc, generated, distinct))| CoverageActionEntry {
            name: name.clone(),
            has_location: loc.is_some(),
            location: loc.clone().unwrap_or_default(),
            generated: *generated,
            distinct: *distinct,
        })
        .collect();
    let init_generated = shared.init_generated.load(Ordering::SeqCst);
    let init_distinct = shared.init_distinct.load(Ordering::SeqCst);
    Ok((cov_map, proto_cov, init_generated, init_distinct))
}

async fn wait_for_cluster_drain_and_flush(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
) {
    let local_drained = || {
        shared.in_flight_work_items.load(Ordering::SeqCst) == 0
            && shared.active_stream_batches.load(Ordering::SeqCst) == 0
    };
    if !shared.is_stopped() {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !local_drained() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        return;
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        let self_ready = shared.workers_done.load(Ordering::SeqCst)
            && shared.active_peer_writers.load(Ordering::SeqCst) == 0
            && local_drained();
        if self_ready {
            let mut all_peers_ready = true;
            for (peer_id, client_opt) in peer_clients.iter().enumerate() {
                if peer_id == shared.node_id {
                    continue;
                }
                let Some(mut client) = client_opt.clone() else {
                    continue;
                };
                if let Ok(Ok(resp)) = tokio::time::timeout(
                    Duration::from_millis(500),
                    client.query_quiescence(QuiescenceProbe {
                        epoch: 0,
                        finalize: false,
                        ..QuiescenceProbe::default()
                    }),
                )
                .await
                {
                    let st = resp.into_inner();
                    if !st.workers_done
                        || st.active_peer_writers > 0
                        || st.active_stream_batches > 0
                        || st.in_flight_work_items > 0
                    {
                        all_peers_ready = false;
                        break;
                    }
                } else {
                    all_peers_ready = false;
                    break;
                }
            }
            if all_peers_ready
                && shared.workers_done.load(Ordering::SeqCst)
                && shared.active_peer_writers.load(Ordering::SeqCst) == 0
                && local_drained()
            {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn run_cluster_dump_barrier(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
) -> Result<(), String> {
    let Some(ref dump_cfg) = plan.dump_cfg else {
        return Ok(());
    };
    wait_for_cluster_drain_and_flush(shared, peer_clients).await;
    let mut nodes_map: BTreeMap<u128, (State, bool)> = BTreeMap::new();
    let mut edges: Vec<(u128, u128, String)> = Vec::new();

    for (shard_lock, _) in &shared.shards {
        let part_shard = shard_lock.lock().expect("shard lock poisoned");
        for (&fp128, entry) in &part_shard.parents {
            nodes_map
                .entry(fp128)
                .or_insert_with(|| (entry.state.clone(), entry.first_is_init));
        }
        for (fp128, state, is_init) in &part_shard.dump_extra_nodes {
            nodes_map
                .entry(*fp128)
                .or_insert_with(|| (state.clone(), *is_init));
        }
        edges.extend(part_shard.dump_edges.iter().cloned());
    }

    for (peer_id, client_opt) in peer_clients.iter().enumerate() {
        if peer_id == shared.node_id {
            continue;
        }
        let mut client = client_opt
            .clone()
            .ok_or_else(|| format!("Missing client for peer {peer_id} in StreamDumpShard"))?;
        let mut stream = client
            .stream_dump_shard(Empty {})
            .await
            .map_err(|e| format!("StreamDumpShard RPC to peer {peer_id} failed: {e}"))?
            .into_inner();
        let cctx = shared.codec_ctx();
        while let Some(chunk) = stream
            .message()
            .await
            .map_err(|e| format!("StreamDumpShard stream error on peer {peer_id}: {e}"))?
        {
            for n in chunk.nodes {
                let fp = join_fp128(n.fp128_lo, n.fp128_hi);
                let st = decode_state_with_ctx(&n.encoded_state, &cctx)
                    .map_err(|e| format!("Failed to decode dump node from peer {peer_id}: {e}"))?;
                nodes_map.entry(fp).or_insert((st, n.is_init));
            }
            for e in chunk.edges {
                let src = join_fp128(e.src_fp128_lo, e.src_fp128_hi);
                let dst = join_fp128(e.dst_fp128_lo, e.dst_fp128_hi);
                edges.push((src, dst, e.action_label));
            }
        }
    }

    edges.sort();
    let mut dc = DumpCollector::new();
    for (fp, (st, is_init)) in nodes_map {
        dc.record_node(fp, st, is_init);
    }
    for (src, dst, lbl) in edges {
        dc.record_edge(src, dst, lbl);
    }
    shared.dump_written.store(true, Ordering::SeqCst);
    write_dump_output(dump_cfg, &plan.run_cfg, &plan.resolved, eval, ctx, &dc)
}

#[allow(clippy::too_many_lines)]
async fn run_cluster_checkpoint_barrier(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    on_violation: bool,
) -> Result<(), String> {
    struct RawChkptNode {
        fp: u128,
        parent_fp: u128,
        depth: u32,
        action_label: String,
        state: State,
        is_init: bool,
        in_frontier: bool,
        inv_checked: bool,
    }

    let Some(ref cdir) = plan.checkpoint_dir else {
        return Ok(());
    };
    wait_for_cluster_drain_and_flush(shared, peer_clients).await;
    let frontier_fps: HashSet<u128> = {
        let q = shared.work_queue.lock().expect("work_queue lock poisoned");
        q.checked_buckets
            .values()
            .chain(q.unchecked_buckets.values())
            .flat_map(|dq| dq.iter().map(|item| item.fp128))
            .collect()
    };

    let mut nodes_by_fp: HashMap<u128, RawChkptNode> = HashMap::new();
    let mut fps_set: HashSet<u128> = HashSet::new();
    let mut raw_liveness_edges: Vec<(u128, u128, String, Option<State>)> = Vec::new();

    for (shard_lock, _) in &shared.shards {
        let part_shard = shard_lock.lock().expect("shard lock poisoned");
        for (&fp128, entry) in &part_shard.parents {
            fps_set.insert(fp128);
            nodes_by_fp.entry(fp128).or_insert_with(|| RawChkptNode {
                fp: fp128,
                parent_fp: entry.parent_fp128,
                depth: entry.depth,
                action_label: entry.action_label.clone(),
                state: entry.state.clone(),
                is_init: entry.first_is_init,
                in_frontier: frontier_fps.contains(&fp128),
                inv_checked: part_shard.inv_checked.contains(&fp128),
            });
        }
        for &fp128 in &part_shard.visited {
            fps_set.insert(fp128);
        }
        for (fp128, parent_fp128, _parent_node, depth, action_label, st) in
            &part_shard.checkpoint_extra_nodes
        {
            fps_set.insert(*fp128);
            nodes_by_fp.entry(*fp128).or_insert_with(|| RawChkptNode {
                fp: *fp128,
                parent_fp: *parent_fp128,
                depth: *depth,
                action_label: action_label.clone(),
                state: st.clone(),
                is_init: false,
                in_frontier: false,
                inv_checked: true,
            });
        }
        for edge in &part_shard.liveness_edges {
            raw_liveness_edges.push((
                edge.src_fp128,
                edge.dst_fp128,
                edge.action_label.clone(),
                edge.concrete_dst.clone(),
            ));
        }
    }

    for (peer_id, client_opt) in peer_clients.iter().enumerate() {
        if peer_id == shared.node_id {
            continue;
        }
        let mut client = client_opt
            .clone()
            .ok_or_else(|| format!("Missing client for peer {peer_id} in StreamCheckpointShard"))?;
        let mut stream = client
            .stream_checkpoint_shard(Empty {})
            .await
            .map_err(|e| format!("StreamCheckpointShard RPC to peer {peer_id} failed: {e}"))?
            .into_inner();
        let cctx = shared.codec_ctx();
        while let Some(chunk) = stream
            .message()
            .await
            .map_err(|e| format!("StreamCheckpointShard stream error on peer {peer_id}: {e}"))?
        {
            for n in chunk.nodes {
                let fp = join_fp128(n.fp128_lo, n.fp128_hi);
                let parent_fp = join_fp128(n.parent_fp128_lo, n.parent_fp128_hi);
                let st = decode_state_with_ctx(&n.encoded_state, &cctx).map_err(|e| {
                    format!("Failed to decode checkpoint node from peer {peer_id}: {e}")
                })?;
                fps_set.insert(fp);
                nodes_by_fp.entry(fp).or_insert_with(|| RawChkptNode {
                    fp,
                    parent_fp,
                    depth: n.depth,
                    action_label: n.action_label,
                    state: st,
                    is_init: n.is_init,
                    in_frontier: n.in_frontier,
                    inv_checked: n.inv_checked,
                });
            }
            for (&lo, &hi) in chunk.extra_fps_lo.iter().zip(chunk.extra_fps_hi.iter()) {
                fps_set.insert(join_fp128(lo, hi));
            }
            for e in chunk.liveness_edges {
                let src = join_fp128(e.src_fp128_lo, e.src_fp128_hi);
                let dst = join_fp128(e.dst_fp128_lo, e.dst_fp128_hi);
                let concrete = if e.has_concrete_dst {
                    Some(
                        decode_state_with_ctx(&e.encoded_concrete_dst, &cctx).map_err(|err| {
                            format!(
                                "Failed to decode checkpoint concrete target from peer {peer_id}: {err}"
                            )
                        })?,
                    )
                } else {
                    None
                };
                raw_liveness_edges.push((src, dst, e.action_label, concrete));
            }
        }
    }

    let mut ordered: Vec<RawChkptNode> = nodes_by_fp.into_values().collect();
    ordered.sort_by_key(|n| (n.depth, n.fp));

    let mut fp_to_sid: HashMap<u128, u32> = HashMap::with_capacity(ordered.len());
    for (idx, n) in ordered.iter().enumerate() {
        let sid =
            u32::try_from(idx).map_err(|_| "Checkpoint state count exceeds u32".to_owned())?;
        fp_to_sid.insert(n.fp, sid);
    }

    let mut rem_frontier = Vec::new();
    let mut parent_store = Vec::with_capacity(ordered.len());
    for (idx, n) in ordered.into_iter().enumerate() {
        let sid = u32::try_from(idx).unwrap_or(u32::MAX);
        if n.in_frontier {
            if !n.inv_checked
                && (!plan.checks.invariants.is_empty() || !plan.checks.box_invariants.is_empty())
            {
                let _ = check_state_invariants(eval, ctx, &plan.checks, &n.state, n.depth, &[]);
            }
            rem_frontier.push(sid);
        }
        let parent = if n.is_init || (n.depth == 0 && n.parent_fp == 0) {
            u32::MAX
        } else {
            fp_to_sid.get(&n.parent_fp).copied().unwrap_or(u32::MAX)
        };
        parent_store.push(eistla_runtime::ParentEntry {
            parent,
            action_label: n.action_label,
            state: n.state,
        });
    }

    if on_violation && rem_frontier.is_empty() {
        return Ok(());
    }

    let mut liveness_edges = Vec::new();
    let mut liveness_edge_targets = Vec::new();
    for (src_fp, dst_fp, lbl, concrete) in raw_liveness_edges {
        if let (Some(&u), Some(&v)) = (fp_to_sid.get(&src_fp), fp_to_sid.get(&dst_fp)) {
            let u_idx = u as usize;
            let v_idx = v as usize;
            liveness_edges.push((u_idx, v_idx, lbl.clone()));
            if let Some(st) = concrete {
                liveness_edge_targets.push((u_idx, v_idx, st, lbl));
            }
        }
    }

    let totals = {
        let cached = *shared
            .final_totals
            .lock()
            .expect("final_totals lock poisoned");
        match cached {
            Some(t) => t,
            None if peer_clients.len() > 1 => {
                poll_all_nodes_best_effort(shared, peer_clients).await
            }
            None => snapshots_to_totals(&[shared.snapshot()]),
        }
    };
    let mut fps: Vec<u128> = fps_set.into_iter().collect();
    fps.sort_unstable();
    let concrete_init_states = shared
        .concrete_init_states
        .lock()
        .expect("concrete_init_states lock poisoned")
        .clone();

    eistla_runtime::write_checkpoint(
        cdir,
        totals.generated_count,
        usize::try_from(totals.max_depth).unwrap_or(usize::MAX),
        &fps,
        &parent_store,
        &rem_frontier,
        &liveness_edges,
        &liveness_edge_targets,
        &concrete_init_states,
        ctx.intern(),
    )?;
    shared.checkpoint_written.store(true, Ordering::SeqCst);
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn run_cluster_liveness_barrier(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    expanded_only: bool,
) -> Result<Option<Violation>, String> {
    let mut vertices_by_fp: HashMap<u128, (u32, bool, State)> = HashMap::new();
    let mut raw_edges: Vec<(u128, u128, String, Option<State>)> = Vec::new();

    for (shard_lock, _) in &shared.shards {
        let part_shard = shard_lock.lock().expect("shard lock poisoned");
        if expanded_only {
            for &fp128 in &part_shard.expanded {
                if let Some(entry) = part_shard.parents.get(&fp128) {
                    vertices_by_fp
                        .entry(fp128)
                        .and_modify(|cur| {
                            if entry.depth < cur.0 {
                                cur.0 = entry.depth;
                            }
                            cur.1 |= entry.first_is_init;
                        })
                        .or_insert_with(|| (entry.depth, entry.first_is_init, entry.state.clone()));
                }
            }
        } else {
            for (&fp128, entry) in &part_shard.parents {
                vertices_by_fp
                    .entry(fp128)
                    .and_modify(|cur| {
                        if entry.depth < cur.0 {
                            cur.0 = entry.depth;
                        }
                        cur.1 |= entry.first_is_init;
                    })
                    .or_insert_with(|| (entry.depth, entry.first_is_init, entry.state.clone()));
            }
        }
        for edge in &part_shard.liveness_edges {
            if expanded_only && !part_shard.expanded.contains(&edge.src_fp128) {
                continue;
            }
            raw_edges.push((
                edge.src_fp128,
                edge.dst_fp128,
                edge.action_label.clone(),
                edge.concrete_dst.clone(),
            ));
        }
    }

    for (peer_id, client_opt) in peer_clients.iter().enumerate() {
        if peer_id == shared.node_id {
            continue;
        }
        let mut client = client_opt
            .clone()
            .ok_or_else(|| format!("Missing client for peer {peer_id} in StreamLivenessShard"))?;
        let mut stream = client
            .stream_liveness_shard(LivenessShardRequest { expanded_only })
            .await
            .map_err(|e| format!("StreamLivenessShard RPC to peer {peer_id} failed: {e}"))?
            .into_inner();
        let cctx = shared.codec_ctx();
        while let Some(chunk) = stream
            .message()
            .await
            .map_err(|e| format!("StreamLivenessShard stream error on peer {peer_id}: {e}"))?
        {
            for v in chunk.vertices {
                let fp = join_fp128(v.fp128_lo, v.fp128_hi);
                let st = decode_state_with_ctx(&v.encoded_state, &cctx).map_err(|e| {
                    format!("Failed to decode liveness vertex from peer {peer_id}: {e}")
                })?;
                vertices_by_fp
                    .entry(fp)
                    .and_modify(|cur| {
                        if v.depth < cur.0 {
                            cur.0 = v.depth;
                        }
                        cur.1 |= v.is_init;
                    })
                    .or_insert((v.depth, v.is_init, st));
            }
            for e in chunk.edges {
                let src = join_fp128(e.src_fp128_lo, e.src_fp128_hi);
                let dst = join_fp128(e.dst_fp128_lo, e.dst_fp128_hi);
                let concrete = if e.has_concrete_dst {
                    Some(
                        decode_state_with_ctx(&e.encoded_concrete_dst, &cctx).map_err(|err| {
                            format!(
                                "Failed to decode concrete liveness target from peer {peer_id}: {err}"
                            )
                        })?,
                    )
                } else {
                    None
                };
                raw_edges.push((src, dst, e.action_label, concrete));
            }
        }
    }

    let mut ordered_vertices: Vec<(u128, u32, bool, State)> = vertices_by_fp
        .into_iter()
        .map(|(fp, (depth, is_init, st))| (fp, depth, is_init, st))
        .collect();
    ordered_vertices.sort_by_key(|(fp, depth, _, _)| (*depth, *fp));

    let mut fp_to_id: HashMap<u128, usize> = HashMap::with_capacity(ordered_vertices.len());
    let mut states: Vec<State> = Vec::with_capacity(ordered_vertices.len());
    let mut init_indices: Vec<usize> = Vec::new();
    for (idx, (fp, _depth, is_init, st)) in ordered_vertices.into_iter().enumerate() {
        fp_to_id.insert(fp, idx);
        if is_init {
            init_indices.push(idx);
        }
        states.push(st);
    }

    let mut resolved_edges: Vec<(usize, usize, String, Option<State>)> = raw_edges
        .into_iter()
        .filter_map(|(src_fp, dst_fp, lbl, concrete)| {
            let u = *fp_to_id.get(&src_fp)?;
            let v = *fp_to_id.get(&dst_fp)?;
            Some((u, v, lbl, concrete))
        })
        .collect();
    resolved_edges.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut adj = vec![Vec::new(); states.len()];
    let mut edge_targets: HashMap<(usize, usize), Vec<State>> = HashMap::new();
    let mut edge_labels: HashMap<(usize, usize, Option<usize>), String> = HashMap::new();
    for (u, v, lbl, concrete) in resolved_edges {
        adj[u].push(v);
        edge_labels
            .entry((u, v, Some(0)))
            .or_insert_with(|| lbl.clone());
        if let Some(target_state) = concrete {
            let entry = edge_targets.entry((u, v)).or_default();
            if !entry.contains(&target_state) {
                let t_idx = entry.len();
                entry.push(target_state);
                edge_labels.insert((u, v, Some(t_idx)), lbl);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    let concrete_init_states = shared
        .concrete_init_states
        .lock()
        .expect("concrete_init_states lock poisoned")
        .clone();
    let graph = StateGraph {
        states,
        init_indices,
        concrete_init_states,
        adj,
        edge_targets,
        edge_labels,
    };

    match check_liveness_exprs_with_assumptions(
        eval,
        ctx,
        &graph,
        &plan.resolved.fairness,
        &plan.resolved.quantified_fairness,
        &plan.resolved.temporal_assumptions,
        &plan.checks.liveness_exprs,
    ) {
        Ok(v) => Ok(v),
        Err(err) => Ok(Some(eval_err_to_violation(&err, 77, false, Vec::new()))),
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) async fn coordinator_quiescence_loop(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: Arc<SharedNodeState>,
    peer_clients: Vec<Option<ClusterServiceClient<Channel>>>,
    poll_interval: Duration,
    started: Instant,
) {
    let mut epoch = 0u64;
    let mut shutdown_rx = shared.subscribe_shutdown();
    let mut next_lncheck_checked: u64 = 1024;
    let mut last_lncheck_poll = Instant::now();
    loop {
        if shared.is_stopped() {
            return;
        }
        let decision = match check_two_phase(&mut epoch, |ep| {
            poll_all_nodes(&shared, &peer_clients, ep)
        })
        .await
        {
            Ok(d) => d,
            Err(err) => {
                if !shared.is_stopped() {
                    shared.set_fatal_error(err);
                }
                return;
            }
        };

        match decision {
            QuiescenceDecision::Aborted => {
                if !shared.is_stopped() && !shared.has_recorded_violation() {
                    tokio::select! {
                        () = wait_for_shutdown(&mut shutdown_rx) => {}
                        () = tokio::time::sleep(Duration::from_millis(500)) => {}
                    }
                }
                if !shared.has_recorded_violation()
                    && shared
                        .fatal_error
                        .lock()
                        .expect("fatal_error lock poisoned")
                        .is_none()
                {
                    shared.set_fatal_error(
                        "Peer aborted without reporting a violation or fatal error".to_owned(),
                    );
                } else {
                    shared.mark_aborted();
                    shared.trigger_shutdown();
                }
                return;
            }
            QuiescenceDecision::Quiescent(totals) => {
                if shared.has_recorded_violation() || shared.is_stopped() {
                    return;
                }
                let (cov_map, proto_cov, init_generated, init_distinct) =
                    match collect_all_node_end_data(&shared, &peer_clients, ctx, &totals).await {
                        Ok(res) => res,
                        Err(msg) => {
                            if !shared.is_stopped() {
                                shared.set_fatal_error(msg);
                            }
                            return;
                        }
                    };
                let coverage = plan
                    .collect_coverage
                    .then(|| build_coverage_stats(init_generated, init_distinct, &cov_map));
                if let Some(ref cov) = coverage {
                    let mut cov_slot = shared
                        .final_coverage
                        .lock()
                        .expect("final_coverage lock poisoned");
                    *cov_slot = Some(cov.clone());
                }

                if let Err(msg) =
                    run_cluster_dump_barrier(plan, eval, ctx, &shared, &peer_clients).await
                {
                    if !shared.is_stopped() {
                        shared.set_fatal_error(msg);
                    }
                    return;
                }

                if plan.track_liveness {
                    match run_cluster_liveness_barrier(
                        plan,
                        eval,
                        ctx,
                        &shared,
                        &peer_clients,
                        false,
                    )
                    .await
                    {
                        Ok(Some(violation)) => {
                            if plan.continue_on_error {
                                broadcast_continue_violation_async(
                                    &shared,
                                    &peer_clients,
                                    &violation,
                                )
                                .await;
                            } else {
                                claim_and_broadcast_violation_with_totals_async(
                                    &shared,
                                    &peer_clients,
                                    &violation,
                                    Some(totals),
                                )
                                .await;
                                return;
                            }
                        }
                        Ok(None) => {}
                        Err(msg) => {
                            if !shared.is_stopped() {
                                shared.set_fatal_error(msg);
                            }
                            return;
                        }
                    }
                }

                let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                let post_stats = CheckStats {
                    states_generated: totals.generated_count,
                    distinct_states: totals.distinct_count,
                    queue_left: usize::try_from(totals.queue_left).unwrap_or(usize::MAX),
                    max_depth: usize::try_from(totals.max_depth).unwrap_or(usize::MAX),
                    states_checked: totals.checked_count,
                    duration_ms,
                    coverage,
                    ..CheckStats::default()
                };
                if let Some(violation) = check_postcondition(eval, ctx, &plan.resolved, &post_stats)
                {
                    claim_and_broadcast_violation_with_totals_async(
                        &shared,
                        &peer_clients,
                        &violation,
                        Some(totals),
                    )
                    .await;
                    return;
                }

                let has_continue_violations = !shared
                    .continue_violations
                    .lock()
                    .expect("continue_violations lock poisoned")
                    .0
                    .is_empty();
                if !has_continue_violations && !shared.has_recorded_violation() {
                    if let Some(ref cdir) = plan.checkpoint_dir {
                        if plan.run_cfg.cleanup {
                            let _ = std::fs::remove_dir_all(cdir);
                        } else if let Err(msg) = run_cluster_checkpoint_barrier(
                            plan,
                            eval,
                            ctx,
                            &shared,
                            &peer_clients,
                            false,
                        )
                        .await
                        {
                            if !shared.is_stopped() {
                                shared.set_fatal_error(msg);
                            }
                            return;
                        }
                    }
                    if plan.run_cfg.cleanup {
                        let rec_used = shared
                            .recovered_dir_used
                            .lock()
                            .expect("recovered_dir_used lock poisoned")
                            .clone();
                        if let Some(rdir) = rec_used {
                            let _ = std::fs::remove_dir_all(rdir);
                        }
                    }
                }

                if shared.has_recorded_violation() || shared.is_stopped() {
                    return;
                }

                let mut finalizations = tokio::task::JoinSet::new();
                for (peer_id, client_opt) in peer_clients.iter().enumerate() {
                    let Some(mut client) = client_opt.clone() else {
                        continue;
                    };
                    let probe = QuiescenceProbe {
                        epoch,
                        finalize: true,
                        total_distinct: totals.distinct_count,
                        total_generated: totals.generated_count,
                        max_depth: totals.max_depth,
                        total_checked: totals.checked_count,
                        total_queue_left: totals.queue_left,
                        coverage: if plan.collect_coverage {
                            proto_cov.clone()
                        } else {
                            Vec::new()
                        },
                        init_generated,
                        init_distinct,
                        has_coverage: plan.collect_coverage,
                    };
                    finalizations
                        .spawn(async move { (peer_id, client.query_quiescence(probe).await) });
                }
                while let Some(joined) = finalizations.join_next().await {
                    match joined {
                        Ok((_peer_id, Ok(_))) => {}
                        Ok((peer_id, Err(status))) => {
                            if !shared.is_stopped() {
                                shared.set_fatal_error(format!(
                                    "Failed to finalize peer {peer_id}: {status}"
                                ));
                                return;
                            }
                        }
                        Err(join_err) => {
                            if !shared.is_stopped() {
                                shared.set_fatal_error(format!("Finalize task failed: {join_err}"));
                                return;
                            }
                        }
                    }
                }
                {
                    let mut slot = shared
                        .final_totals
                        .lock()
                        .expect("final_totals lock poisoned");
                    *slot = Some(totals);
                }
                shared.mark_finished();
                shared.trigger_full_shutdown();
                return;
            }
            QuiescenceDecision::NotReady => {
                if plan.track_liveness
                    && plan.lncheck_default
                    && last_lncheck_poll.elapsed() >= Duration::from_millis(200)
                {
                    last_lncheck_poll = Instant::now();
                    if let Ok(snaps) = poll_all_nodes(&shared, &peer_clients, epoch).await {
                        let sum_checked: u64 = snaps.iter().map(|s| s.checked_count).sum();
                        if sum_checked >= next_lncheck_checked {
                            match run_cluster_liveness_barrier(
                                plan,
                                eval,
                                ctx,
                                &shared,
                                &peer_clients,
                                true,
                            )
                            .await
                            {
                                Ok(Some(violation)) => {
                                    let partial_totals = snapshots_to_totals(&snaps);
                                    claim_and_broadcast_violation_with_totals_async(
                                        &shared,
                                        &peer_clients,
                                        &violation,
                                        Some(partial_totals),
                                    )
                                    .await;
                                    return;
                                }
                                Ok(None) => {}
                                Err(msg) => {
                                    if !shared.is_stopped() {
                                        shared.set_fatal_error(msg);
                                    }
                                    return;
                                }
                            }
                            next_lncheck_checked =
                                sum_checked.saturating_mul(2).max(next_lncheck_checked + 1);
                        }
                    }
                }
                tokio::select! {
                    () = wait_for_shutdown(&mut shutdown_rx) => return,
                    () = tokio::time::sleep(poll_interval) => {}
                }
            }
        }
    }
}

async fn poll_all_nodes(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    epoch: u64,
) -> Result<Vec<NodeSnapshot>, String> {
    let mut snapshots = Vec::with_capacity(peer_clients.len());
    for (idx, client_opt) in peer_clients.iter().enumerate() {
        if idx == shared.node_id {
            snapshots.push(shared.snapshot());
            continue;
        }
        let mut client = client_opt
            .clone()
            .ok_or_else(|| format!("Missing client for peer {idx}"))?;
        let resp = client
            .query_quiescence(QuiescenceProbe {
                epoch,
                finalize: false,
                ..QuiescenceProbe::default()
            })
            .await
            .map_err(|e| format!("QueryQuiescence failed on peer {idx}: {e}"))?
            .into_inner();
        if !resp.fatal_error.is_empty() {
            return Err(format!("Peer {idx} fatal error: {}", resp.fatal_error));
        }
        snapshots.push(NodeSnapshot {
            node_id: usize::try_from(resp.node_id).unwrap_or(idx),
            sent_count: resp.sent_count,
            recv_count: resp.recv_count,
            active_workers: resp.active_workers,
            distinct_count: resp.distinct_count,
            generated_count: resp.generated_count,
            max_depth: resp.max_depth,
            aborted: resp.aborted,
            checked_count: resp.checked_count,
            queue_left: resp.queue_left,
            graceful_exit: resp.graceful_exit,
        });
    }
    Ok(snapshots)
}

pub(crate) fn check_assumes(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) -> bool {
    let _scope = TlcScopeGuard::push(TlcScopeState {
        level: 0,
        diameter: 1,
        distinct: 0,
        queue: 0,
        rng_state: None,
    });
    let spec = eval.spec();
    for (idx, assume_def) in spec.assumes.iter().enumerate() {
        match eval.eval_assume(ctx, idx) {
            Ok(true) => {}
            Ok(false) => {
                let v = Violation::AssumptionFalse {
                    span: assume_def.span,
                };
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return false;
            }
            Err(err) => {
                let v = Violation::AssumptionEvalError {
                    span: assume_def.span,
                    message: err.message(),
                };
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return false;
            }
        }
    }
    true
}

pub(crate) fn cluster_view_fp128(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    view_op: Option<OpId>,
    state: &State,
    static_str_count: u16,
    static_atom_count: u16,
) -> EvalResult<u128> {
    if let Some(vop) = view_op {
        let view_val = eval.eval_op(ctx, vop, &state.0, None, false, &[])?;
        let projected = State(Box::from([view_val]));
        cluster_canonical_fp128(ctx, &projected, static_str_count, static_atom_count)
    } else {
        cluster_canonical_fp128(ctx, state, static_str_count, static_atom_count)
    }
}

fn check_init_properties_all(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    trace: &[TraceState],
) -> (Vec<Violation>, Option<Violation>) {
    let mut vs = Vec::new();
    for (label, expr, span) in &checks.init_checks {
        match eval_bool_hir(eval, ctx, expr, state, "PROPERTY") {
            Ok(true) => {}
            Ok(false) => vs.push(Violation::ActionProperty {
                label: label.clone(),
                span: Some(*span),
                in_init: true,
                trace: trace.to_vec(),
            }),
            Err(err) => {
                return (
                    vs,
                    Some(eval_error_to_violation(&err, 75, 75, true, trace.to_vec())),
                );
            }
        }
    }
    for (name, op) in &checks.invariants {
        match eval_bool_op(eval, ctx, *op, state, None, "Invariant") {
            Ok(true) => {}
            Ok(false) => vs.push(Violation::Invariant {
                name: name.clone(),
                in_init: true,
                trace: trace.to_vec(),
            }),
            Err(err) => {
                return (
                    vs,
                    Some(eval_error_to_violation(&err, 75, 75, true, trace.to_vec())),
                );
            }
        }
    }
    for (name, expr, _) in &checks.box_invariants {
        match eval_bool_hir(eval, ctx, expr, state, "Invariant") {
            Ok(true) => {}
            Ok(false) => vs.push(Violation::Invariant {
                name: name.clone(),
                in_init: true,
                trace: trace.to_vec(),
            }),
            Err(err) => {
                return (
                    vs,
                    Some(eval_error_to_violation(&err, 75, 75, true, trace.to_vec())),
                );
            }
        }
    }
    (vs, None)
}

#[allow(clippy::too_many_lines)]
fn seed_coordinator_init(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    if !check_assumes(eval, ctx, shared, peer_clients, rt_handle) {
        return;
    }

    if plan.resolved.is_assume_only {
        let regs = ctx.tlc_registers_snapshot();
        shared.merge_collected_registers(&regs);
        if plan.nodes.len() > 1 && !broadcast_tlc_registers(shared, peer_clients, rt_handle, &regs)
        {
            return;
        }
        shared.init_completed.store(true, Ordering::SeqCst);
        shared.mark_init_ready();
        return;
    }

    if let Some(ref rec_dir) = plan.recover_dir {
        recover_coordinator_state(plan, eval, ctx, shared, peer_clients, rt_handle, rec_dir);
        return;
    }

    let init_states = if plan.resolved.has_init {
        let _init_scope = TlcScopeGuard::push(TlcScopeState {
            level: 0,
            diameter: 1,
            distinct: 0,
            queue: 0,
            rng_state: None,
        });
        match eval_init_plan(eval, ctx, &plan.init) {
            Ok(states) => states,
            Err(err) => {
                let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
        }
    } else {
        Vec::new()
    };

    let mut seen_init = HashSet::new();
    let mut pending_remote: Vec<(usize, OutgoingItem)> = Vec::new();
    for s0 in init_states {
        if shared.is_stopped() {
            break;
        }
        shared.generated_count.fetch_add(1, Ordering::SeqCst);
        shared.init_generated.fetch_add(1, Ordering::SeqCst);
        let init_trace = vec![TraceState {
            action_label: INIT_LABEL.to_owned(),
            state: s0.clone(),
        }];
        let s0_fp_seed = s0.fingerprint128().unwrap_or(0);
        {
            let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: i64::try_from(seen_init.len().saturating_add(1)).unwrap_or(i64::MAX),
                queue: i64::try_from(seen_init.len().saturating_add(1)).unwrap_or(i64::MAX),
                rng_state: Some(mix_state_rng_seed(
                    ctx.rng_seed(),
                    s0_fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
            let init_prov = ClusterInitTraceProvider { state: &s0 };
            let init_trace_guard = TlcTraceGuard::push(&init_prov);
            if plan.continue_on_error {
                let (vs, fatal) =
                    check_init_properties_all(eval, ctx, &plan.checks, &s0, &init_trace);
                for v in vs {
                    record_and_broadcast_continue_violation(shared, peer_clients, rt_handle, &v);
                }
                if let Some(f) = fatal {
                    drop(init_trace_guard);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &f);
                    return;
                }
            } else if let Some(violation) =
                check_init_properties(eval, ctx, &plan.checks, &s0, &init_trace)
            {
                drop(init_trace_guard);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &violation);
                return;
            }
            match eval_all_state_constraints(eval, ctx, &plan.resolved, &s0) {
                Ok(true) => {}
                Ok(false) => {
                    drop(init_trace_guard);
                    continue;
                }
                Err(err) => {
                    drop(init_trace_guard);
                    let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    return;
                }
            }
        }

        let s0 = if plan.resolved.view.is_none() {
            match canonicalize_state_lazy_sets(&s0) {
                Ok(c) => c.into_owned(),
                Err(err) => {
                    let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    return;
                }
            }
        } else {
            s0
        };
        let cctx = shared.codec_ctx();
        let s0_enc = encode_state_with_ctx_opt(&s0, &cctx, plan.resolved.view.is_some());
        let fp128 = match cluster_view_fp128(
            eval,
            ctx,
            plan.resolved.view,
            &s0,
            shared.static_str_count,
            shared.static_atom_count,
        ) {
            Ok(fp) => fp,
            Err(err) => {
                let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
        };
        if plan.track_liveness {
            shared
                .concrete_init_states
                .lock()
                .expect("concrete_init_states lock poisoned")
                .push(s0.clone());
        }
        if !seen_init.insert(fp128) {
            continue;
        }
        shared.init_distinct.fetch_add(1, Ordering::SeqCst);

        let owner = owner_for_fp(fp128, plan.nodes.len());
        if owner == 0 {
            if plan.nodes.len() > 1
                && let Err(err) = s0_enc
            {
                let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
            shared.ingest_state_with_inv(fp128, 0, u32::MAX, 0, INIT_LABEL.to_owned(), s0, true);
        } else {
            let encoded_state = match s0_enc {
                Ok(b) => b,
                Err(err) => {
                    let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    return;
                }
            };
            pending_remote.push((
                owner,
                OutgoingItem {
                    fp128,
                    parent_fp128: 0,
                    parent_node: u32::MAX,
                    depth: 0,
                    action_label: INIT_LABEL.to_owned(),
                    encoded_state,
                    skip_enqueue: false,
                    inv_checked: true,
                    register_updates: Vec::new(),
                },
            ));
        }
    }

    if !plan.resolved.is_assume_only && !plan.has_next && !shared.is_stopped() {
        let v = Violation::EvalFailure {
            exit_code: 75,
            message: "No next state actions defined to generate successor states from.".to_owned(),
            trace: Vec::new(),
        };
        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
        return;
    }

    if ctx.tlc_exit_requested() {
        trigger_cluster_exit(shared, peer_clients, rt_handle);
    }

    let regs = ctx.tlc_registers_snapshot();
    shared.merge_collected_registers(&regs);
    if plan.nodes.len() > 1 {
        if !pending_remote.is_empty()
            && let Err(err_msg) = send_remote_init_states_sync(
                plan.nodes.len(),
                plan.batch_size,
                shared,
                peer_clients,
                rt_handle,
                pending_remote,
            )
        {
            shared.set_fatal_error(err_msg);
            return;
        }
        if !broadcast_tlc_registers(shared, peer_clients, rt_handle, &regs) {
            return;
        }
    }

    shared.init_completed.store(true, Ordering::SeqCst);
    shared.mark_init_ready();
}

#[allow(clippy::too_many_lines)]
fn recover_coordinator_state(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    rec_dir: &std::path::Path,
) {
    let resolved_rec = if rec_dir.is_relative() {
        plan.run_cfg.work_dir.join(rec_dir)
    } else {
        rec_dir.to_path_buf()
    };
    *shared
        .recovered_dir_used
        .lock()
        .expect("recovered_dir_used lock poisoned") = Some(resolved_rec.clone());

    let spec_arc = Arc::new(eval.spec().clone());
    let shared_ctx = ctx.shared_context();
    let rec = match eistla_runtime::read_checkpoint(
        &resolved_rec,
        ctx.intern(),
        Some(&spec_arc),
        shared_ctx.as_ref(),
    ) {
        Ok(r) => r,
        Err(msg) => {
            let v = Violation::EvalFailure {
                exit_code: 255,
                message: msg,
                trace: Vec::new(),
            };
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
            return;
        }
    };

    if !plan.resolved.is_assume_only && !plan.has_next {
        let v = Violation::EvalFailure {
            exit_code: 75,
            message: "No next state actions defined to generate successor states from.".to_owned(),
            trace: Vec::new(),
        };
        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
        return;
    }

    let n_entries = rec.parent_store.len();
    let mut id_to_fp = Vec::with_capacity(n_entries);
    let mut id_to_owner = Vec::with_capacity(n_entries);
    for entry in &rec.parent_store {
        let fp = match cluster_view_fp128(
            eval,
            ctx,
            plan.resolved.view,
            &entry.state,
            shared.static_str_count,
            shared.static_atom_count,
        ) {
            Ok(fp) => fp,
            Err(err) => {
                let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
        };
        id_to_owner.push(u32::try_from(owner_for_fp(fp, plan.nodes.len())).unwrap_or(u32::MAX));
        id_to_fp.push(fp);
    }

    let mut id_to_depth: Vec<Option<u32>> = vec![None; n_entries];
    for sid in 0..n_entries {
        if id_to_depth[sid].is_some() {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = sid;
        let base_depth = loop {
            if let Some(d) = id_to_depth[cur] {
                break d;
            }
            let p = rec.parent_store[cur].parent;
            if p == u32::MAX || (p as usize) >= n_entries || chain.contains(&cur) {
                id_to_depth[cur] = Some(0);
                break 0;
            }
            chain.push(cur);
            cur = p as usize;
        };
        let mut d = base_depth;
        while let Some(idx) = chain.pop() {
            d = d.saturating_add(1);
            id_to_depth[idx] = Some(d);
        }
    }

    let frontier_set: HashSet<u32> = rec.frontier.iter().copied().collect();
    let known_fps: HashSet<u128> = id_to_fp.iter().copied().collect();
    shared
        .generated_count
        .store(rec.states_generated, Ordering::SeqCst);
    shared.max_depth.fetch_max(
        u32::try_from(rec.max_depth).unwrap_or(u32::MAX),
        Ordering::SeqCst,
    );
    let rec_examined = u64::try_from(rec.fps.len()).unwrap_or(u64::MAX);
    let rec_queue = rec.frontier.len();
    *shared
        .recovered_info
        .lock()
        .expect("recovered_info lock poisoned") = Some((rec_examined, rec_queue));

    if plan.track_liveness {
        shared
            .concrete_init_states
            .lock()
            .expect("concrete_init_states lock poisoned")
            .extend(rec.liveness_init_states);

        let mut target_map: HashMap<(usize, usize), Vec<(State, String)>> = HashMap::new();
        for (u, v, st, lbl) in rec.liveness_edge_targets {
            target_map.entry((u, v)).or_default().push((st, lbl));
        }
        for (u, v, lbl) in rec.liveness_edges {
            if let (Some(&src_fp), Some(&dst_fp)) = (id_to_fp.get(u), id_to_fp.get(v)) {
                let mut edges_for_src = Vec::new();
                if let Some(targets) = target_map.get(&(u, v)) {
                    for (st, tlbl) in targets {
                        edges_for_src.push(LocalLivenessEdge {
                            src_fp128: src_fp,
                            dst_fp128: dst_fp,
                            action_label: tlbl.clone(),
                            concrete_dst: Some(st.clone()),
                        });
                    }
                } else {
                    edges_for_src.push(LocalLivenessEdge {
                        src_fp128: src_fp,
                        dst_fp128: dst_fp,
                        action_label: lbl,
                        concrete_dst: None,
                    });
                }
                shared.record_liveness_shard_data(src_fp, edges_for_src, false);
            }
        }
    }

    let cctx = shared.codec_ctx();
    let allow_lazy = shared.allow_lazy_state_wire.load(Ordering::Relaxed);
    let mut pending_remote: Vec<(usize, OutgoingItem)> = Vec::new();

    for (sid, entry) in rec.parent_store.into_iter().enumerate() {
        let fp128 = id_to_fp[sid];
        let owner = owner_for_fp(fp128, plan.nodes.len());
        let depth = id_to_depth[sid].unwrap_or(0);
        let is_frontier = frontier_set.contains(&(u32::try_from(sid).unwrap_or(u32::MAX)));
        let (parent_fp128, parent_node) = if entry.parent == u32::MAX {
            (0, u32::MAX)
        } else {
            let p = entry.parent as usize;
            (
                id_to_fp.get(p).copied().unwrap_or(0),
                id_to_owner.get(p).copied().unwrap_or(u32::MAX),
            )
        };
        if owner == 0 {
            if plan.nodes.len() > 1
                && let Err(err) = encode_state_with_ctx_opt(&entry.state, &cctx, allow_lazy)
            {
                let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
            if is_frontier {
                shared.ingest_state_with_inv(
                    fp128,
                    parent_fp128,
                    parent_node,
                    depth,
                    entry.action_label,
                    entry.state,
                    true,
                );
            } else {
                shared.ingest_recovered_state(
                    fp128,
                    parent_fp128,
                    parent_node,
                    depth,
                    entry.action_label,
                    entry.state,
                );
            }
        } else {
            let encoded_state = match encode_state_with_ctx_opt(&entry.state, &cctx, allow_lazy) {
                Ok(b) => b,
                Err(err) => {
                    let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    return;
                }
            };
            pending_remote.push((
                owner,
                OutgoingItem {
                    fp128,
                    parent_fp128,
                    parent_node,
                    depth,
                    action_label: entry.action_label,
                    encoded_state,
                    skip_enqueue: !is_frontier,
                    inv_checked: true,
                    register_updates: Vec::new(),
                },
            ));
        }
    }

    for fp128 in rec.fps {
        if known_fps.contains(&fp128) {
            continue;
        }
        let owner = owner_for_fp(fp128, plan.nodes.len());
        if owner == 0 {
            shared.ingest_visited_only(fp128);
        } else {
            pending_remote.push((
                owner,
                OutgoingItem {
                    fp128,
                    parent_fp128: 0,
                    parent_node: u32::MAX,
                    depth: 0,
                    action_label: String::new(),
                    encoded_state: Vec::new(),
                    skip_enqueue: true,
                    inv_checked: true,
                    register_updates: Vec::new(),
                },
            ));
        }
    }

    let regs = ctx.tlc_registers_snapshot();
    shared.merge_collected_registers(&regs);
    if plan.nodes.len() > 1 {
        if !pending_remote.is_empty()
            && let Err(err_msg) = send_remote_init_states_sync(
                plan.nodes.len(),
                plan.batch_size,
                shared,
                peer_clients,
                rt_handle,
                pending_remote,
            )
        {
            shared.set_fatal_error(err_msg);
            return;
        }
        if !broadcast_tlc_registers(shared, peer_clients, rt_handle, &regs) {
            return;
        }
    }

    shared.init_completed.store(true, Ordering::SeqCst);
    shared.mark_init_ready();
}

pub(crate) fn send_remote_init_states_sync(
    num_nodes: usize,
    batch_size: usize,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    pending_remote: Vec<(usize, OutgoingItem)>,
) -> Result<(), String> {
    let mut by_owner: Vec<Vec<OutgoingItem>> = (0..num_nodes).map(|_| Vec::new()).collect();
    for (owner, item) in pending_remote {
        if owner < num_nodes {
            by_owner[owner].push(item);
        }
    }

    rt_handle.block_on(async {
        let mut joins = tokio::task::JoinSet::new();
        for (owner, items) in by_owner.into_iter().enumerate() {
            if items.is_empty() || owner == shared.node_id {
                continue;
            }
            let mut client = peer_clients
                .get(owner)
                .and_then(Clone::clone)
                .ok_or_else(|| format!("Missing client for peer {owner} during Init seeding"))?;
            let expected_count = u64::try_from(items.len()).unwrap_or(u64::MAX);
            shared.sent_count.fetch_add(expected_count, Ordering::SeqCst);

            let mut batches = Vec::new();
            let mut current = Vec::with_capacity(batch_size);
            let mut batch_seq = 0u64;
            for item in items {
                current.push(to_proto_state_item(item));
                if current.len() >= batch_size {
                    batch_seq += 1;
                    batches.push(StateBatch {
                        sender_node: 0,
                        batch_seq,
                        items: std::mem::take(&mut current),
                    });
                }
            }
            if !current.is_empty() {
                batch_seq += 1;
                batches.push(StateBatch {
                    sender_node: 0,
                    batch_seq,
                    items: current,
                });
            }

            joins.spawn(async move {
                let ack = client
                    .stream_states(Request::new(tokio_stream::iter(batches)))
                    .await
                    .map_err(|e| format!("Init StreamStates RPC to peer {owner} failed: {e}"))?
                    .into_inner();
                if ack.states_acked != expected_count {
                    return Err(format!(
                        "Init StreamStates to peer {owner} acked {} states, expected {expected_count}",
                        ack.states_acked
                    ));
                }
                Ok::<(), String>(())
            });
        }

        while let Some(joined) = joins.join_next().await {
            match joined {
                Ok(Ok(())) => {}
                Ok(Err(msg)) => {
                    joins.abort_all();
                    return Err(msg);
                }
                Err(e) => {
                    joins.abort_all();
                    return Err(format!("Init StreamStates task failed: {e}"));
                }
            }
        }
        Ok(())
    })
}

pub(crate) fn broadcast_tlc_registers(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    regs: &[(i64, Value)],
) -> bool {
    let cctx = shared.codec_ctx();
    let mut entries = Vec::with_capacity(regs.len());
    for (reg, val) in regs {
        match encode_value_with_ctx(val, &cctx) {
            Ok(encoded_value) => entries.push(RegisterEntry {
                reg: *reg,
                encoded_value,
            }),
            Err(err) => {
                let v = eval_error_to_violation(&err, 75, 75, false, Vec::new());
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return false;
            }
        }
    }
    let rec_info = *shared
        .recovered_info
        .lock()
        .expect("recovered_info lock poisoned");
    let (has_recovered, recovered_examined, recovered_queue) = rec_info
        .map_or((false, 0, 0), |(e, q)| {
            (true, e, u64::try_from(q).unwrap_or(u64::MAX))
        });
    let sync_res: Result<(), String> = rt_handle.block_on(async {
        let mut joins = tokio::task::JoinSet::new();
        for (peer_id, client_opt) in peer_clients.iter().enumerate() {
            let Some(mut client) = client_opt.clone() else {
                continue;
            };
            let req = SyncRegistersRequest {
                entries: entries.clone(),
                has_recovered,
                recovered_examined,
                recovered_queue,
            };
            joins.spawn(async move {
                client
                    .sync_registers(req)
                    .await
                    .map_err(|e| format!("SyncRegisters RPC to peer {peer_id} failed: {e}"))?;
                Ok::<(), String>(())
            });
        }
        while let Some(joined) = joins.join_next().await {
            match joined {
                Ok(Ok(())) => {}
                Ok(Err(msg)) => {
                    joins.abort_all();
                    return Err(msg);
                }
                Err(e) => {
                    joins.abort_all();
                    return Err(format!("SyncRegisters task failed: {e}"));
                }
            }
        }
        Ok(())
    });
    if let Err(err_msg) = sync_res {
        if !shared.is_stopped() && !shared.has_recorded_violation() {
            let mut rx = shared.subscribe_shutdown();
            rt_handle.block_on(async {
                tokio::select! {
                    () = wait_for_shutdown(&mut rx) => {}
                    () = tokio::time::sleep(Duration::from_secs(2)) => {}
                }
            });
            if !shared.is_stopped() && !shared.has_recorded_violation() {
                shared.set_fatal_error(err_msg);
            }
        }
        return false;
    }
    true
}

fn eval_init_plan(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    init: &InitPlan,
) -> eistla_ir::EvalResult<Vec<State>> {
    match init {
        InitPlan::Op(op) => eval.generate_init(ctx, *op),
        InitPlan::Expr(expr) => eval.generate_init_expr(ctx, expr),
        InitPlan::Empty => Ok(Vec::new()),
    }
}

fn eval_next_plan_with(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    next: &NextPlan,
    state: &State,
    sink: &mut dyn FnMut(Transition) -> eistla_ir::EvalResult<bool>,
) -> eistla_ir::EvalResult<()> {
    match next {
        NextPlan::Op(op) => eval.generate_next_with(ctx, *op, state, sink),
        NextPlan::OrOps(ops) => {
            for &op in ops {
                let mut keep_going = true;
                eval.generate_next_with(ctx, op, state, &mut |tr| {
                    let cont = sink(tr)?;
                    if !cont {
                        keep_going = false;
                    }
                    Ok(cont)
                })?;
                if !keep_going {
                    break;
                }
            }
            Ok(())
        }
        NextPlan::Expr(expr) => eval.generate_next_expr_with(ctx, expr, state, sink),
        NextPlan::Empty => Ok(()),
    }
}

fn eval_bool_op(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    op: OpId,
    state: &State,
    next_state: Option<&State>,
    what: &str,
) -> eistla_ir::EvalResult<bool> {
    let next_partial: Option<Vec<Option<Value>>> =
        next_state.map(|s| s.0.iter().cloned().map(Some).collect());
    let val = eval.eval_op(ctx, op, &state.0, next_partial.as_deref(), false, &[])?;
    match val {
        Value::Bool(b) => Ok(b),
        _ => Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: format!("{what} must evaluate to a boolean"),
            },
            eval.spec().op(op).span,
        )),
    }
}

fn eval_bool_hir(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
    state: &State,
    what: &str,
) -> eistla_ir::EvalResult<bool> {
    let val = eval.eval_hir(ctx, expr, &state.0, None, false)?;
    match val {
        Value::Bool(b) => Ok(b),
        _ => Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: format!("{what} must evaluate to a boolean"),
            },
            expr.span().unwrap_or_default(),
        )),
    }
}

fn check_init_properties(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    trace: &[TraceState],
) -> Option<Violation> {
    for (label, expr, span) in &checks.init_checks {
        match eval_bool_hir(eval, ctx, expr, state, "PROPERTY") {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::ActionProperty {
                    label: label.clone(),
                    span: Some(*span),
                    in_init: true,
                    trace: trace.to_vec(),
                });
            }
            Err(err) => return Some(eval_error_to_violation(&err, 75, 75, true, trace.to_vec())),
        }
    }
    check_state_invariants(eval, ctx, checks, state, 0, trace)
}

fn check_state_invariants(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    depth: u32,
    trace: &[TraceState],
) -> Option<Violation> {
    let in_init = depth == 0;
    let inv_err_code = if in_init { 75 } else { 76 };
    for (name, op) in &checks.invariants {
        match eval_bool_op(eval, ctx, *op, state, None, "Invariant") {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: trace.to_vec(),
                });
            }
            Err(err) => {
                return Some(eval_error_to_violation(
                    &err,
                    inv_err_code,
                    inv_err_code,
                    in_init,
                    trace.to_vec(),
                ));
            }
        }
    }
    for (name, expr, _) in &checks.box_invariants {
        match eval_bool_hir(eval, ctx, expr, state, "Invariant") {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: trace.to_vec(),
                });
            }
            Err(err) => {
                return Some(eval_error_to_violation(
                    &err,
                    inv_err_code,
                    inv_err_code,
                    in_init,
                    trace.to_vec(),
                ));
            }
        }
    }
    None
}

fn check_action_props(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    action_props: &[ActionPropCheck],
    state: &State,
    next_state: &State,
    trace_with_next: &[TraceState],
) -> Option<Violation> {
    for prop in action_props {
        match eval_box_action_check(eval, ctx, prop, state, next_state) {
            Ok(true) => {}
            Ok(false) => {
                return Some(Violation::ActionProperty {
                    label: prop.display_label.clone(),
                    span: prop.span,
                    in_init: false,
                    trace: trace_with_next.to_vec(),
                });
            }
            Err(err) => {
                let code = action_prop_eval_err_code(&err);
                return Some(eval_error_to_violation(
                    &err,
                    code,
                    14,
                    false,
                    trace_with_next.to_vec(),
                ));
            }
        }
    }
    None
}

fn worker_loop(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    let _reg_guard = TlcWorkerRegGuard::enter(HashMap::new());
    while let Some(item) = shared.pop_work() {
        shared.in_flight_work_items.fetch_add(1, Ordering::SeqCst);
        let _in_flight_guard = InFlightWorkGuard(shared);
        shared.checked_count.fetch_add(1, Ordering::SeqCst);
        let ok = process_work_item(
            plan,
            eval,
            ctx,
            shared,
            outbound_txs,
            peer_clients,
            rt_handle,
            item,
        );
        // Release parent's pending_work ONLY AFTER all local pushes and sent_count updates.
        shared.pending_work.fetch_sub(1, Ordering::SeqCst);
        if !ok || shared.is_stopped() {
            break;
        }
    }
}

pub(crate) struct StepRegFlushGuard<'a> {
    pub(crate) ctx: &'a dyn EvalContext,
    pub(crate) shared: &'a Arc<SharedNodeState>,
    pub(crate) peer_clients: &'a [Option<ClusterServiceClient<Channel>>],
    pub(crate) rt_handle: &'a tokio::runtime::Handle,
}

impl Drop for StepRegFlushGuard<'_> {
    fn drop(&mut self) {
        let dirty = tlc_worker_regs_drain();
        if !dirty.is_empty() {
            let updates: Vec<(i64, Value)> = dirty.into_iter().collect();
            self.shared.merge_collected_registers(&updates);
            self.ctx.tlc_registers_restore(&updates);
            if !self.shared.is_stopped() && self.peer_clients.len() > 1 {
                let _ = broadcast_tlc_registers(
                    self.shared,
                    self.peer_clients,
                    self.rt_handle,
                    &updates,
                );
            }
        }
    }
}

pub(crate) fn drain_and_restore_pending_registers(shared: &SharedNodeState, ctx: &dyn EvalContext) {
    if shared.has_pending_registers.load(Ordering::Acquire) {
        let mut guard = shared
            .pending_registers
            .lock()
            .expect("pending_registers lock poisoned");
        if !guard.is_empty() {
            let regs = std::mem::take(&mut *guard);
            ctx.tlc_registers_restore(&regs);
        }
        shared.has_pending_registers.store(false, Ordering::Release);
    }
}

pub(crate) fn flush_dirty_registers(
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) -> bool {
    let dirty = tlc_worker_regs_drain();
    if dirty.is_empty() {
        return true;
    }
    let updates: Vec<(i64, Value)> = dirty.into_iter().collect();
    shared.merge_collected_registers(&updates);
    ctx.tlc_registers_restore(&updates);
    if peer_clients.len() > 1 {
        return broadcast_tlc_registers(shared, peer_clients, rt_handle, &updates);
    }
    true
}

fn check_state_invariants_all(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    state: &State,
    depth: u32,
    trace: &[TraceState],
) -> (Vec<Violation>, Option<Violation>) {
    let in_init = depth == 0;
    let inv_err_code = if in_init { 75 } else { 76 };
    let mut vs = Vec::new();
    for (name, op) in &checks.invariants {
        match eval_bool_op(eval, ctx, *op, state, None, "Invariant") {
            Ok(true) => {}
            Ok(false) => {
                vs.push(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: trace.to_vec(),
                });
                if !in_init {
                    return (vs, None);
                }
            }
            Err(err) => {
                return (
                    vs,
                    Some(eval_error_to_violation(
                        &err,
                        inv_err_code,
                        inv_err_code,
                        in_init,
                        trace.to_vec(),
                    )),
                );
            }
        }
    }
    for (name, expr, _) in &checks.box_invariants {
        match eval_bool_hir(eval, ctx, expr, state, "Invariant") {
            Ok(true) => {}
            Ok(false) => {
                vs.push(Violation::Invariant {
                    name: name.clone(),
                    in_init,
                    trace: trace.to_vec(),
                });
                if !in_init {
                    return (vs, None);
                }
            }
            Err(err) => {
                return (
                    vs,
                    Some(eval_error_to_violation(
                        &err,
                        inv_err_code,
                        inv_err_code,
                        in_init,
                        trace.to_vec(),
                    )),
                );
            }
        }
    }
    (vs, None)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn process_work_item(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    item: QueuedState,
) -> bool {
    let _step_reg_flush = StepRegFlushGuard {
        ctx,
        shared,
        peer_clients,
        rt_handle,
    };
    reset_local_violation_raised();
    let QueuedState {
        fp128,
        depth,
        state,
    } = item;

    drain_and_restore_pending_registers(shared, ctx);

    let cur_fp_seed = state.fingerprint128().unwrap_or(0);
    let max_d = shared.max_depth.load(Ordering::Relaxed).max(depth);
    let distinct_now =
        i64::try_from(shared.distinct_count.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
    let queue_now = i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);

    let has_invs = !plan.checks.invariants.is_empty() || !plan.checks.box_invariants.is_empty();

    // Node 0 already checked depth-0 Init states before routing them.
    if depth > 0 && has_invs {
        if shared.try_claim_inv_check(fp128) {
            let local_exit_before = current_thread_tlc_exit_epoch();
            let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                level: i64::from(depth),
                diameter: i64::from(max_d).saturating_add(1),
                distinct: distinct_now,
                queue: queue_now,
                rng_state: Some(mix_state_rng_seed(
                    ctx.rng_seed(),
                    cur_fp_seed,
                    0xA5A5_5A5A_u64,
                )),
            });
            let cur_trace_prov = ClusterTraceProvider {
                shared,
                peer_clients,
                rt_handle,
                base_fp128: fp128,
                extra_child: None,
                incoming: None,
                outgoing: None,
            };
            let _inv_trace = TlcTraceGuard::push(&cur_trace_prov);
            if plan.continue_on_error {
                let (vs, fatal) =
                    check_state_invariants_all(eval, ctx, &plan.checks, &state, depth, &[]);
                if current_thread_tlc_exit_epoch() != local_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(fp128);
                    return true;
                }
                if fatal.is_some() || vs.iter().any(|v| !shared.has_continue_violation(v)) {
                    if let Some(trace) = reconstruct_trace_sync(
                        shared,
                        peer_clients,
                        rt_handle,
                        fp128,
                        shared.node_id,
                    ) {
                        for v in vs {
                            if shared.has_continue_violation(&v) {
                                continue;
                            }
                            let full_v = bind_violation_trace(v, trace.clone());
                            record_and_broadcast_continue_violation(
                                shared,
                                peer_clients,
                                rt_handle,
                                &full_v,
                            );
                        }
                        if let Some(f) = fatal {
                            let full_f = bind_violation_trace(f, trace);
                            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &full_f);
                            return false;
                        }
                    } else if fatal.is_some() {
                        if plan.checkpoint_dir.is_some()
                            && shared.is_stopped()
                            && !take_local_violation_raised()
                        {
                            shared.requeue_unexpanded(QueuedState {
                                fp128,
                                depth,
                                state,
                            });
                            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
                        }
                        return false;
                    }
                }
            } else if let Some(violation) = check_state_on_worker(
                eval,
                ctx,
                &plan.checks,
                shared,
                peer_clients,
                rt_handle,
                fp128,
                depth,
                &state,
            ) {
                if current_thread_tlc_exit_epoch() != local_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(fp128);
                    return true;
                }
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &violation);
                return false;
            }
            if ctx.tlc_exit_requested() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
            }
            shared.mark_inv_checked(fp128);
        } else if !shared.wait_for_inv_checked(fp128) {
            if plan.checkpoint_dir.is_some()
                && shared.is_stopped()
                && !take_local_violation_raised()
            {
                shared.requeue_unexpanded(QueuedState {
                    fp128,
                    depth,
                    state,
                });
                shared.checked_count.fetch_sub(1, Ordering::SeqCst);
            }
            return false;
        }
        if !flush_dirty_registers(ctx, shared, peer_clients, rt_handle) {
            if plan.checkpoint_dir.is_some()
                && shared.is_stopped()
                && !take_local_violation_raised()
            {
                shared.requeue_unexpanded(QueuedState {
                    fp128,
                    depth,
                    state,
                });
                shared.checked_count.fetch_sub(1, Ordering::SeqCst);
            }
            return false;
        }
    }

    if shared.is_stopped() {
        if plan.checkpoint_dir.is_some() && !take_local_violation_raised() {
            shared.requeue_unexpanded(QueuedState {
                fp128,
                depth,
                state,
            });
            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
        }
        return false;
    }

    if ctx.tlc_exit_requested() || shared.is_exit_requested() {
        shared.requeue_unexpanded(QueuedState {
            fp128,
            depth,
            state,
        });
        if ctx.tlc_exit_requested() {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
        }
        return true;
    }

    let mut any_transition = false;
    let mut aborted = false;
    let mut stopped_clean = false;
    let mut pending_inv_err: Option<PendingInvErr> = None;
    let mut pre_exit_states: Vec<PreExitCandidate> = Vec::new();
    let mut step_dispatched_remote: HashSet<u128> = HashSet::new();
    let mut local_liveness_edges: Vec<LocalLivenessEdge> = Vec::new();
    let mut local_dump_edges: Vec<(u128, u128, String)> = Vec::new();
    let next_res = {
        let next_lvl = i64::from(depth).saturating_add(1);
        let _next_scope = TlcScopeGuard::push(TlcScopeState {
            level: next_lvl,
            diameter: i64::from(max_d).saturating_add(1),
            distinct: i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
                .unwrap_or(i64::MAX),
            queue: i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
            rng_state: Some(mix_state_rng_seed(ctx.rng_seed(), cur_fp_seed, 0)),
        });
        let parent_trace_prov = ClusterTraceProvider {
            shared,
            peer_clients,
            rt_handle,
            base_fp128: fp128,
            extra_child: None,
            incoming: None,
            outgoing: None,
        };
        let _parent_trace = TlcTraceGuard::push(&parent_trace_prov);
        let step_exit_before = ctx.tlc_exit_requested();
        let initial_gen_exit_epoch = current_thread_tlc_exit_epoch();
        let mut gen_exit_epoch = initial_gen_exit_epoch;
        let next_res = eval_next_plan_with(eval, ctx, &plan.next, &state, &mut |tr| {
            let cur_gen_epoch = current_thread_tlc_exit_epoch();
            let this_tr_triggered_exit = cur_gen_epoch != gen_exit_epoch;
            gen_exit_epoch = cur_gen_epoch;
            let step_exit = StepExitGuard {
                exit_before: step_exit_before,
                this_tr_triggered_exit,
                cur_gen_epoch,
            };
            if shared.is_stopped() {
                aborted = true;
                return Ok(false);
            }
            if !plan.continue_on_error
                && let Some(mut first) = pending_inv_err.take()
            {
                if step_exit.triggered_locally() {
                    stopped_clean = true;
                    return Ok(false);
                }
                if has_invs {
                    let local_exit_before = current_thread_tlc_exit_epoch();
                    if let Some(second_v) = check_state_invariants(
                        eval,
                        ctx,
                        &plan.checks,
                        &tr.state,
                        depth.saturating_add(1),
                        &[],
                    ) {
                        if current_thread_tlc_exit_epoch() != local_exit_before {
                            trigger_cluster_exit(shared, peer_clients, rt_handle);
                            stopped_clean = true;
                            return Ok(false);
                        }
                        if is_inv_type_err_violation(&second_v) {
                            if let Violation::EvalFailure { exit_code, .. } = &mut first.violation {
                                *exit_code = 75;
                            }
                            if !check_pre_exit_invariants(
                                plan,
                                eval,
                                ctx,
                                shared,
                                peer_clients,
                                rt_handle,
                                fp128,
                                depth,
                                &mut pre_exit_states,
                            ) {
                                aborted = true;
                                return Ok(false);
                            }
                            report_lazy_transition_violation(
                                shared,
                                peer_clients,
                                rt_handle,
                                fp128,
                                plan.node_id,
                                first.label,
                                first.state,
                                first.violation,
                            );
                            aborted = true;
                            return Ok(false);
                        }
                    }
                    if current_thread_tlc_exit_epoch() != local_exit_before {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        stopped_clean = true;
                        return Ok(false);
                    }
                }
                pending_inv_err = Some(first);
                return Ok(true);
            }
            any_transition = true;
            if ctx.tlc_exit_requested()
                && !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    fp128,
                    depth,
                    &mut pre_exit_states,
                )
            {
                aborted = true;
                return Ok(false);
            }
            match process_transition(
                plan,
                eval,
                ctx,
                shared,
                outbound_txs,
                peer_clients,
                rt_handle,
                fp128,
                depth,
                &state,
                tr,
                step_exit,
                &mut pre_exit_states,
                &mut step_dispatched_remote,
                &mut local_liveness_edges,
                &mut local_dump_edges,
                &mut pending_inv_err,
            ) {
                TransitionControl::Continue => Ok(true),
                TransitionControl::StopClean => {
                    stopped_clean = true;
                    Ok(false)
                }
                TransitionControl::Abort => {
                    aborted = true;
                    Ok(false)
                }
            }
        });
        (next_res, step_exit_before, initial_gen_exit_epoch)
    };
    let (next_res, step_exit_before, initial_gen_exit_epoch) = next_res;

    if aborted {
        if plan.track_liveness || plan.dump_cfg.is_some() {
            shared.record_liveness_shard_data(fp128, local_liveness_edges, plan.track_liveness);
            shared.record_dump_edges(fp128, local_dump_edges);
        }
        if plan.checkpoint_dir.is_some() && !take_local_violation_raised() && shared.is_stopped() {
            shared.requeue_unexpanded(QueuedState {
                fp128,
                depth,
                state,
            });
            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
        }
        return false;
    }
    if stopped_clean {
        if plan.track_liveness || plan.dump_cfg.is_some() {
            shared.record_liveness_shard_data(fp128, local_liveness_edges, plan.track_liveness);
            shared.record_dump_edges(fp128, local_dump_edges);
        }
        if ctx.tlc_exit_requested() {
            if !check_pre_exit_invariants(
                plan,
                eval,
                ctx,
                shared,
                peer_clients,
                rt_handle,
                fp128,
                depth,
                &mut pre_exit_states,
            ) {
                return false;
            }
            trigger_cluster_exit(shared, peer_clients, rt_handle);
        }
        return true;
    }
    if let Some(mut first) = pending_inv_err.take() {
        if plan.track_liveness || plan.dump_cfg.is_some() {
            shared.record_liveness_shard_data(fp128, local_liveness_edges, plan.track_liveness);
            shared.record_dump_edges(fp128, local_dump_edges);
        }
        if !check_pre_exit_invariants(
            plan,
            eval,
            ctx,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &mut pre_exit_states,
        ) {
            return false;
        }
        if step_exit_before || current_thread_tlc_exit_epoch() != initial_gen_exit_epoch {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
            return true;
        }
        if let Err(ref err) = next_res
            && let Violation::EvalFailure { exit_code, .. } = &mut first.violation
        {
            *exit_code = next_eval_err_code(err);
        }
        report_lazy_transition_violation(
            shared,
            peer_clients,
            rt_handle,
            fp128,
            plan.node_id,
            first.label,
            first.state,
            first.violation,
        );
        return false;
    }
    if let Err(err) = next_res {
        if plan.track_liveness || plan.dump_cfg.is_some() {
            shared.record_liveness_shard_data(fp128, local_liveness_edges, plan.track_liveness);
            shared.record_dump_edges(fp128, local_dump_edges);
        }
        if !check_pre_exit_invariants(
            plan,
            eval,
            ctx,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &mut pre_exit_states,
        ) {
            return false;
        }
        if step_exit_before || current_thread_tlc_exit_epoch() != initial_gen_exit_epoch {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
            return true;
        }
        if let Some(trace) =
            reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
        {
            let code = next_eval_err_code(&err);
            let v = eval_error_to_violation(&err, code, 14, false, trace);
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
        } else if plan.checkpoint_dir.is_some()
            && !take_local_violation_raised()
            && shared.is_stopped()
        {
            shared.requeue_unexpanded(QueuedState {
                fp128,
                depth,
                state,
            });
            shared.checked_count.fetch_sub(1, Ordering::SeqCst);
        }
        return false;
    }

    if plan.track_liveness || plan.dump_cfg.is_some() {
        shared.record_liveness_shard_data(fp128, local_liveness_edges, plan.track_liveness);
        shared.record_dump_edges(fp128, local_dump_edges);
    }

    if ctx.tlc_exit_requested() {
        if !check_pre_exit_invariants(
            plan,
            eval,
            ctx,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &mut pre_exit_states,
        ) {
            return false;
        }
        trigger_cluster_exit(shared, peer_clients, rt_handle);
    }

    if !any_transition && plan.check_deadlock && !ctx.tlc_exit_requested() {
        let term_res = match plan.resolved.terminal {
            Some(term_op) => eval_bool_op(eval, ctx, term_op, &state, None, "TERMINAL"),
            None => Ok(false),
        };
        match term_res {
            Ok(true) => {}
            Ok(false) => {
                if let Some(trace) =
                    reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
                {
                    let v = Violation::Deadlock { trace };
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                } else if plan.checkpoint_dir.is_some()
                    && !take_local_violation_raised()
                    && shared.is_stopped()
                {
                    shared.requeue_unexpanded(QueuedState {
                        fp128,
                        depth,
                        state,
                    });
                    shared.checked_count.fetch_sub(1, Ordering::SeqCst);
                }
                return false;
            }
            Err(err) => {
                if let Some(trace) =
                    reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
                {
                    let v = eval_error_to_violation(&err, 75, 75, false, trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                } else if plan.checkpoint_dir.is_some()
                    && !take_local_violation_raised()
                    && shared.is_stopped()
                {
                    shared.requeue_unexpanded(QueuedState {
                        fp128,
                        depth,
                        state,
                    });
                    shared.checked_count.fetch_sub(1, Ordering::SeqCst);
                }
                return false;
            }
        }
    }

    true
}

pub(crate) struct PendingInvErr {
    pub(crate) label: String,
    pub(crate) state: State,
    pub(crate) violation: Violation,
}

pub(crate) struct PreExitCandidate {
    pub(crate) label: String,
    pub(crate) state: State,
    pub(crate) fp128: u128,
    pub(crate) owner: usize,
}

pub(crate) fn is_remote_candidate_inv_checked(
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    fp128: u128,
    owner: usize,
) -> bool {
    let Some(mut client) = peer_clients.get(owner).and_then(Clone::clone) else {
        return false;
    };
    let (fp_lo, fp_hi) = split_fp128(fp128);
    let Ok(resp) = rt_handle.block_on(async move {
        tokio::time::timeout(
            Duration::from_secs(2),
            client.fetch_parent(ParentRequest {
                fp128_lo: fp_lo,
                fp128_hi: fp_hi,
            }),
        )
        .await
    }) else {
        return false;
    };
    resp.is_ok_and(|r| r.into_inner().inv_checked)
}

pub(crate) fn is_remote_candidate_visited(
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    fp128: u128,
    owner: usize,
) -> bool {
    let Some(mut client) = peer_clients.get(owner).and_then(Clone::clone) else {
        return false;
    };
    let (fp_lo, fp_hi) = split_fp128(fp128);
    let Ok(resp) = rt_handle.block_on(async move {
        tokio::time::timeout(
            Duration::from_secs(2),
            client.fetch_parent(ParentRequest {
                fp128_lo: fp_lo,
                fp128_hi: fp_hi,
            }),
        )
        .await
    }) else {
        return false;
    };
    resp.is_ok_and(|r| r.into_inner().in_visited)
}

pub(crate) fn is_state_inv_checked_before_dispatch(
    plan: &ClusterPlan,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    fp128: u128,
) -> bool {
    let owner = owner_for_fp(fp128, plan.nodes.len());
    if owner == plan.node_id {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let partition = shared.shards[shard_idx]
            .0
            .lock()
            .expect("shard lock poisoned");
        return partition.inv_checked.contains(&fp128);
    }
    if shared.was_remote_visited_only_locally(fp128) {
        return true;
    }
    is_remote_candidate_inv_checked(peer_clients, rt_handle, fp128, owner)
}

#[derive(Clone, Copy)]
pub(crate) struct StepExitGuard {
    pub(crate) exit_before: bool,
    pub(crate) this_tr_triggered_exit: bool,
    pub(crate) cur_gen_epoch: u64,
}

impl StepExitGuard {
    #[inline]
    pub(crate) fn triggered_locally(self) -> bool {
        self.exit_before
            || self.this_tr_triggered_exit
            || current_thread_tlc_exit_epoch() != self.cur_gen_epoch
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_pre_exit_invariants(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    parent_depth: u32,
    pre_exit_states: &mut Vec<PreExitCandidate>,
) -> bool {
    if pre_exit_states.is_empty() {
        return true;
    }
    let exit_before = ctx.tlc_exit_requested();
    let loop_exit_epoch = current_thread_tlc_exit_epoch();
    let next_depth = parent_depth.saturating_add(1);
    let max_d = shared.max_depth.load(Ordering::Relaxed).max(parent_depth);
    let distinct_now = i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
        .unwrap_or(i64::MAX)
        .max(1);
    let queue_now = i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);

    for cand in pre_exit_states.drain(..) {
        if current_thread_tlc_exit_epoch() != loop_exit_epoch {
            break;
        }
        if is_remote_candidate_inv_checked(peer_clients, rt_handle, cand.fp128, cand.owner)
            && (exit_before || !shared.is_exit_requested())
        {
            continue;
        }
        let cand_fp_seed = cand.state.fingerprint128().unwrap_or(0);
        let _cand_scope = TlcScopeGuard::push(TlcScopeState {
            level: i64::from(next_depth),
            diameter: i64::from(max_d).saturating_add(2),
            distinct: distinct_now,
            queue: queue_now,
            rng_state: Some(mix_state_rng_seed(
                ctx.rng_seed(),
                cand_fp_seed,
                0xA5A5_5A5A_u64,
            )),
        });
        let cand_exit_before = current_thread_tlc_exit_epoch();
        if let Some(quick) =
            check_state_invariants(eval, ctx, &plan.checks, &cand.state, next_depth, &[])
        {
            if current_thread_tlc_exit_epoch() != cand_exit_before {
                shared.mark_inv_checked(cand.fp128);
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return true;
            }
            report_lazy_transition_violation(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                cand.label,
                cand.state,
                quick,
            );
            return false;
        }
        if current_thread_tlc_exit_epoch() != cand_exit_before {
            trigger_cluster_exit(shared, peer_clients, rt_handle);
            break;
        }
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransitionControl {
    Continue,
    StopClean,
    Abort,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchOutcome {
    Local,
    PendingInvErr,
    Remote {
        fp128: u128,
        owner: usize,
        inv_checked: bool,
    },
    StopClean,
    Aborted,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn process_transition(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    parent_depth: u32,
    state: &State,
    tr: Transition,
    step_exit: StepExitGuard,
    pre_exit_states: &mut Vec<PreExitCandidate>,
    step_dispatched_remote: &mut HashSet<u128>,
    local_liveness_edges: &mut Vec<LocalLivenessEdge>,
    local_dump_edges: &mut Vec<(u128, u128, String)>,
    pending_inv_err: &mut Option<PendingInvErr>,
) -> TransitionControl {
    let label = format_action_label(
        tr.action_name.as_deref(),
        tr.span,
        &eval.spec().module_names,
    );
    let act_key = tr.action_name.clone().unwrap_or_else(|| "Next".to_owned());
    let act_loc = tr.span.map(|s| s.format_tlc(&eval.spec().module_names));
    shared.record_action_generated(&act_key, act_loc, 1);

    let next_lvl = i64::from(parent_depth).saturating_add(1);
    let child_fp_seed = tr.state.fingerprint128().unwrap_or(0);
    let _child_scope = TlcScopeGuard::push(TlcScopeState {
        level: next_lvl,
        diameter: i64::from(shared.max_depth.load(Ordering::Relaxed).max(parent_depth))
            .saturating_add(2),
        distinct: i64::try_from(shared.distinct_count.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
        queue: i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
        rng_state: Some(mix_state_rng_seed(
            ctx.rng_seed(),
            child_fp_seed,
            0xA5A5_5A5A_u64,
        )),
    });
    let has_constraints = !plan.resolved.action_constraints.is_empty()
        || !plan.resolved.constraints.is_empty()
        || plan.resolved.type_constraint.is_some();
    let has_invs = !plan.checks.invariants.is_empty() || !plan.checks.box_invariants.is_empty();
    let tr_action = TlcActionInfo {
        name: tr.action_name.clone().unwrap_or_default(),
        span: tr.span,
        context: None,
    };
    let action_trace_prov = ClusterTraceProvider {
        shared,
        peer_clients,
        rt_handle,
        base_fp128: parent_fp128,
        extra_child: None,
        incoming: None,
        outgoing: Some(tr_action.clone()),
    };
    let _action_trace = TlcTraceGuard::push(&action_trace_prov);

    if has_constraints {
        let mut in_model = true;
        match eval_action_constraints(
            eval,
            ctx,
            &plan.resolved.action_constraints,
            state,
            &tr.state,
        ) {
            Ok(true) => {}
            Ok(false) => in_model = false,
            Err(err) => {
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return TransitionControl::Abort;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return TransitionControl::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    tr.state,
                    &err,
                );
                return TransitionControl::Abort;
            }
        }
        if in_model {
            match eval_all_state_constraints(eval, ctx, &plan.resolved, &tr.state) {
                Ok(true) => {}
                Ok(false) => in_model = false,
                Err(err) => {
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return TransitionControl::Abort;
                    }
                    if step_exit.triggered_locally() {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        return TransitionControl::StopClean;
                    }
                    report_transition_error(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        tr.state,
                        &err,
                    );
                    return TransitionControl::Abort;
                }
            }
        }
        if !in_model {
            if plan.continue_on_error {
                let (vs, fatal) = check_state_invariants_all(
                    eval,
                    ctx,
                    &plan.checks,
                    &tr.state,
                    parent_depth.saturating_add(1),
                    &[],
                );
                for v in vs {
                    report_continue_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        &label,
                        &tr.state,
                        v,
                    );
                }
                if let Some(mut f) = fatal {
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    if is_inv_type_err_violation(&f) {
                        if let Some(mut first) = pending_inv_err.take() {
                            if let Violation::EvalFailure { exit_code, .. } = &mut first.violation {
                                *exit_code = 75;
                            }
                            if !check_pre_exit_invariants(
                                plan,
                                eval,
                                ctx,
                                shared,
                                peer_clients,
                                rt_handle,
                                parent_fp128,
                                parent_depth,
                                pre_exit_states,
                            ) {
                                return TransitionControl::Abort;
                            }
                            report_lazy_transition_violation(
                                shared,
                                peer_clients,
                                rt_handle,
                                parent_fp128,
                                plan.node_id,
                                first.label,
                                first.state,
                                first.violation,
                            );
                            return TransitionControl::Abort;
                        }
                        if let Violation::EvalFailure { exit_code, .. } = &mut f {
                            *exit_code = 255;
                        }
                        *pending_inv_err = Some(PendingInvErr {
                            label,
                            state: tr.state,
                            violation: f,
                        });
                        return TransitionControl::Continue;
                    }
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        tr.state,
                        f,
                    );
                    return TransitionControl::Abort;
                }
            } else if let Some(quick) = check_state_invariants(
                eval,
                ctx,
                &plan.checks,
                &tr.state,
                parent_depth.saturating_add(1),
                &[],
            ) {
                if step_exit.triggered_locally() {
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return TransitionControl::Abort;
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    return TransitionControl::StopClean;
                }
                if is_inv_type_err_violation(&quick) {
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    *pending_inv_err = Some(PendingInvErr {
                        label,
                        state: tr.state,
                        violation: quick,
                    });
                    return TransitionControl::Continue;
                }
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return TransitionControl::Abort;
                }
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    tr.state,
                    quick,
                );
                return TransitionControl::Abort;
            }
            if !plan.checks.action_props.is_empty()
                && let Some(quick) =
                    check_action_props(eval, ctx, &plan.checks.action_props, state, &tr.state, &[])
            {
                if plan.continue_on_error && matches!(quick, Violation::ActionProperty { .. }) {
                    report_continue_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        &label,
                        &tr.state,
                        quick,
                    );
                } else {
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return TransitionControl::Abort;
                    }
                    if step_exit.triggered_locally() {
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        shared.generated_count.fetch_add(1, Ordering::SeqCst);
                        return TransitionControl::StopClean;
                    }
                    shared.generated_count.fetch_add(1, Ordering::SeqCst);
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        tr.state,
                        quick,
                    );
                    return TransitionControl::Abort;
                }
            }
            shared.generated_count.fetch_add(1, Ordering::SeqCst);
            if ctx.tlc_exit_requested() {
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return TransitionControl::Abort;
                }
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return TransitionControl::StopClean;
            }
            return TransitionControl::Continue;
        }
    }

    let mut already_checked_exit_inv = false;
    if ctx.tlc_exit_requested() {
        if !check_pre_exit_invariants(
            plan,
            eval,
            ctx,
            shared,
            peer_clients,
            rt_handle,
            parent_fp128,
            parent_depth,
            pre_exit_states,
        ) {
            return TransitionControl::Abort;
        }
        trigger_cluster_exit(shared, peer_clients, rt_handle);
        if has_invs {
            let already_visited = match cluster_view_fp128(
                eval,
                ctx,
                plan.resolved.view,
                &tr.state,
                shared.static_str_count,
                shared.static_atom_count,
            ) {
                Ok(fp) => {
                    step_dispatched_remote.contains(&fp)
                        || is_state_inv_checked_before_dispatch(
                            plan,
                            shared,
                            peer_clients,
                            rt_handle,
                            fp,
                        )
                }
                Err(_) => false,
            };
            if already_visited {
                dispatch_successor_visited_only(
                    plan,
                    eval,
                    ctx,
                    shared,
                    outbound_txs,
                    parent_fp128,
                    parent_depth,
                    label.clone(),
                    &tr.state,
                );
                if !plan.checks.action_props.is_empty()
                    && let Some(quick) = check_action_props(
                        eval,
                        ctx,
                        &plan.checks.action_props,
                        state,
                        &tr.state,
                        &[],
                    )
                {
                    if step_exit.triggered_locally() {
                        return TransitionControl::StopClean;
                    }
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        tr.state,
                        quick,
                    );
                    return TransitionControl::Abort;
                }
                return TransitionControl::Continue;
            }
            if let Some(quick) = check_state_invariants(
                eval,
                ctx,
                &plan.checks,
                &tr.state,
                parent_depth.saturating_add(1),
                &[],
            ) {
                if step_exit.triggered_locally() {
                    dispatch_successor_visited_only(
                        plan,
                        eval,
                        ctx,
                        shared,
                        outbound_txs,
                        parent_fp128,
                        parent_depth,
                        label,
                        &tr.state,
                    );
                    return TransitionControl::StopClean;
                }
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    tr.state,
                    quick,
                );
                return TransitionControl::Abort;
            }
            already_checked_exit_inv = true;
        }
    }

    let pre_snap = if !ctx.tlc_exit_requested() && has_invs && !already_checked_exit_inv {
        Some((label.clone(), tr.state.clone()))
    } else {
        None
    };

    match dispatch_successor(
        plan,
        eval,
        ctx,
        shared,
        outbound_txs,
        peer_clients,
        rt_handle,
        parent_fp128,
        parent_depth,
        state,
        label,
        tr.state,
        step_exit,
        pre_exit_states,
        step_dispatched_remote,
        already_checked_exit_inv,
        has_invs,
        local_liveness_edges,
        local_dump_edges,
        pending_inv_err,
    ) {
        DispatchOutcome::Local | DispatchOutcome::PendingInvErr => TransitionControl::Continue,
        DispatchOutcome::Remote {
            fp128,
            owner,
            inv_checked,
        } => {
            step_dispatched_remote.insert(fp128);
            if let Some((pre_label, pre_state)) = pre_snap
                && !inv_checked
                && !ctx.tlc_exit_requested()
                && !pre_exit_states.iter().any(|c| c.fp128 == fp128)
            {
                pre_exit_states.push(PreExitCandidate {
                    label: pre_label,
                    state: pre_state,
                    fp128,
                    owner,
                });
            }
            TransitionControl::Continue
        }
        DispatchOutcome::StopClean => TransitionControl::StopClean,
        DispatchOutcome::Aborted => TransitionControl::Abort,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_successor_visited_only(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    parent_fp128: u128,
    parent_depth: u32,
    label: String,
    next_state: &State,
) {
    shared.generated_count.fetch_add(1, Ordering::SeqCst);
    let Ok(next_fp) = cluster_view_fp128(
        eval,
        ctx,
        plan.resolved.view,
        next_state,
        shared.static_str_count,
        shared.static_atom_count,
    ) else {
        return;
    };
    let owner = owner_for_fp(next_fp, plan.nodes.len());
    if owner == plan.node_id {
        shared.ingest_visited_only(next_fp);
        return;
    }
    shared.record_remote_visited_only(next_fp);
    let self_node_u32 = u32::try_from(plan.node_id).unwrap_or(u32::MAX);
    route_remote_state(
        shared,
        outbound_txs,
        owner,
        OutgoingItem {
            fp128: next_fp,
            parent_fp128,
            parent_node: self_node_u32,
            depth: parent_depth.saturating_add(1),
            action_label: label,
            encoded_state: Vec::new(),
            skip_enqueue: true,
            inv_checked: true,
            register_updates: Vec::new(),
        },
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatch_successor(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    parent_depth: u32,
    parent_state: &State,
    label: String,
    next_state: State,
    step_exit: StepExitGuard,
    pre_exit_states: &mut Vec<PreExitCandidate>,
    step_dispatched_remote: &mut HashSet<u128>,
    already_checked_inv: bool,
    has_invs: bool,
    local_liveness_edges: &mut Vec<LocalLivenessEdge>,
    local_dump_edges: &mut Vec<(u128, u128, String)>,
    pending_inv_err: &mut Option<PendingInvErr>,
) -> DispatchOutcome {
    shared.generated_count.fetch_add(1, Ordering::SeqCst);
    let next_state = if plan.resolved.view.is_none() {
        match canonicalize_state_lazy_sets(&next_state) {
            Ok(c) => c.into_owned(),
            Err(err) => {
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return DispatchOutcome::Aborted;
            }
        }
    } else {
        next_state
    };
    let next_fp = match cluster_view_fp128(
        eval,
        ctx,
        plan.resolved.view,
        &next_state,
        shared.static_str_count,
        shared.static_atom_count,
    ) {
        Ok(fp) => fp,
        Err(err) => {
            if !check_pre_exit_invariants(
                plan,
                eval,
                ctx,
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                parent_depth,
                pre_exit_states,
            ) {
                return DispatchOutcome::Aborted;
            }
            if step_exit.triggered_locally() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return DispatchOutcome::StopClean;
            }
            report_transition_error(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                label,
                next_state,
                &err,
            );
            return DispatchOutcome::Aborted;
        }
    };

    let need_concrete_dst = plan.resolved.view.is_some() || !ctx.symmetry_perms().is_empty();
    let concrete_dst_opt = (plan.track_liveness && need_concrete_dst).then(|| next_state.clone());

    if plan.dump_cfg.is_some() {
        local_dump_edges.push((parent_fp128, next_fp, label.clone()));
    }

    let owner = owner_for_fp(next_fp, plan.nodes.len());
    let next_depth = parent_depth.saturating_add(1);
    let self_node_u32 = u32::try_from(plan.node_id).unwrap_or(u32::MAX);
    if !flush_dirty_registers(ctx, shared, peer_clients, rt_handle) {
        if plan.dump_cfg.is_some() {
            shared.record_dump_node(next_fp, next_state, false);
        }
        return DispatchOutcome::Aborted;
    }
    if owner == plan.node_id {
        if already_checked_inv || !has_invs {
            if !plan.checks.action_props.is_empty()
                && let Some(quick) = check_action_props(
                    eval,
                    ctx,
                    &plan.checks.action_props,
                    parent_state,
                    &next_state,
                    &[],
                )
            {
                if plan.continue_on_error && matches!(quick, Violation::ActionProperty { .. }) {
                    report_continue_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        &label,
                        &next_state,
                        quick,
                    );
                } else {
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        if plan.dump_cfg.is_some() {
                            shared.record_dump_node(next_fp, next_state, false);
                        }
                        return DispatchOutcome::Aborted;
                    }
                    if step_exit.triggered_locally() {
                        if plan.dump_cfg.is_some() {
                            shared.record_dump_node(next_fp, next_state, false);
                        }
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        return DispatchOutcome::StopClean;
                    }
                    if plan.dump_cfg.is_some() {
                        shared.record_dump_node(next_fp, next_state.clone(), false);
                    }
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        next_state,
                        quick,
                    );
                    return DispatchOutcome::Aborted;
                }
            }
            if plan.nodes.len() > 1
                && let Err(err) = check_state_encodable_with_lazy_fallback(
                    &next_state,
                    plan.resolved.view.is_some(),
                )
            {
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    if plan.dump_cfg.is_some() {
                        shared.record_dump_node(next_fp, next_state, false);
                    }
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    if plan.dump_cfg.is_some() {
                        shared.record_dump_node(next_fp, next_state, false);
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                if plan.dump_cfg.is_some() {
                    shared.record_dump_node(next_fp, next_state.clone(), false);
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return DispatchOutcome::Aborted;
            }
            if plan.track_liveness {
                local_liveness_edges.push(LocalLivenessEdge {
                    src_fp128: parent_fp128,
                    dst_fp128: next_fp,
                    action_label: label.clone(),
                    concrete_dst: concrete_dst_opt,
                });
            }
            if !flush_dirty_registers(ctx, shared, peer_clients, rt_handle) {
                if plan.dump_cfg.is_some() {
                    shared.record_dump_node(next_fp, next_state, false);
                }
                return DispatchOutcome::Aborted;
            }
            shared.ingest_state_with_inv(
                next_fp,
                parent_fp128,
                self_node_u32,
                next_depth,
                label,
                next_state,
                already_checked_inv,
            );
            return DispatchOutcome::Local;
        }
        let (is_new, needs_inv_check) = shared.admit_local_state(
            next_fp,
            parent_fp128,
            self_node_u32,
            next_depth,
            label.clone(),
            next_state.clone(),
            true,
        );
        if needs_inv_check {
            let distinct_now = i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
                .unwrap_or(i64::MAX)
                .max(1);
            let max_d = shared.max_depth.load(Ordering::Relaxed).max(parent_depth);
            let queue_now =
                i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
            let fp_seed = next_state.fingerprint128().unwrap_or(0);
            let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                level: i64::from(next_depth),
                diameter: i64::from(max_d).saturating_add(2),
                distinct: distinct_now,
                queue: queue_now,
                rng_state: Some(mix_state_rng_seed(ctx.rng_seed(), fp_seed, 0xA5A5_5A5A_u64)),
            });
            let child_trace_prov = ClusterTraceProvider {
                shared,
                peer_clients,
                rt_handle,
                base_fp128: parent_fp128,
                extra_child: Some((label.clone(), &next_state)),
                incoming: Some(TlcActionInfo {
                    name: label.split(" line ").next().unwrap_or("").to_owned(),
                    span: None,
                    context: None,
                }),
                outgoing: None,
            };
            let child_trace_guard = TlcTraceGuard::push(&child_trace_prov);
            let local_exit_before = current_thread_tlc_exit_epoch();
            if plan.continue_on_error {
                let (vs, fatal) = check_state_invariants_all(
                    eval,
                    ctx,
                    &plan.checks,
                    &next_state,
                    next_depth,
                    &[],
                );
                drop(child_trace_guard);
                if current_thread_tlc_exit_epoch() != local_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(next_fp);
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    return DispatchOutcome::StopClean;
                }
                for v in vs {
                    report_continue_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        &label,
                        &next_state,
                        v,
                    );
                }
                if let Some(mut f) = fatal {
                    if step_exit.triggered_locally() {
                        if !check_pre_exit_invariants(
                            plan,
                            eval,
                            ctx,
                            shared,
                            peer_clients,
                            rt_handle,
                            parent_fp128,
                            parent_depth,
                            pre_exit_states,
                        ) {
                            return DispatchOutcome::Aborted;
                        }
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        shared.mark_inv_checked(next_fp);
                        return DispatchOutcome::StopClean;
                    }
                    if is_inv_type_err_violation(&f) {
                        shared.mark_inv_checked(next_fp);
                        if let Some(mut first) = pending_inv_err.take() {
                            if let Violation::EvalFailure { exit_code, .. } = &mut first.violation {
                                *exit_code = 75;
                            }
                            if !check_pre_exit_invariants(
                                plan,
                                eval,
                                ctx,
                                shared,
                                peer_clients,
                                rt_handle,
                                parent_fp128,
                                parent_depth,
                                pre_exit_states,
                            ) {
                                return DispatchOutcome::Aborted;
                            }
                            report_lazy_transition_violation(
                                shared,
                                peer_clients,
                                rt_handle,
                                parent_fp128,
                                plan.node_id,
                                first.label,
                                first.state,
                                first.violation,
                            );
                            return DispatchOutcome::Aborted;
                        }
                        if let Violation::EvalFailure { exit_code, .. } = &mut f {
                            *exit_code = 255;
                        }
                        *pending_inv_err = Some(PendingInvErr {
                            label,
                            state: next_state,
                            violation: f,
                        });
                        return DispatchOutcome::PendingInvErr;
                    }
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        next_state,
                        f,
                    );
                    return DispatchOutcome::Aborted;
                }
            } else if let Some(quick) =
                check_state_invariants(eval, ctx, &plan.checks, &next_state, next_depth, &[])
            {
                drop(child_trace_guard);
                if current_thread_tlc_exit_epoch() != local_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(next_fp);
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    return DispatchOutcome::StopClean;
                }
                if step_exit.triggered_locally() {
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    shared.mark_inv_checked(next_fp);
                    return DispatchOutcome::StopClean;
                }
                if is_inv_type_err_violation(&quick) {
                    shared.mark_inv_checked(next_fp);
                    *pending_inv_err = Some(PendingInvErr {
                        label,
                        state: next_state,
                        violation: quick,
                    });
                    return DispatchOutcome::PendingInvErr;
                }
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    quick,
                );
                return DispatchOutcome::Aborted;
            }
            if ctx.tlc_exit_requested() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
            }
            shared.mark_inv_checked(next_fp);
        } else if !plan.checks.action_props.is_empty() && !shared.wait_for_inv_checked(next_fp) {
            return DispatchOutcome::Aborted;
        }
        if !plan.checks.action_props.is_empty()
            && let Some(quick) = check_action_props(
                eval,
                ctx,
                &plan.checks.action_props,
                parent_state,
                &next_state,
                &[],
            )
        {
            if plan.continue_on_error && matches!(quick, Violation::ActionProperty { .. }) {
                report_continue_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    &label,
                    &next_state,
                    quick,
                );
            } else {
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                if plan.checkpoint_dir.is_some() {
                    shared.record_checkpoint_extra_node(
                        next_fp,
                        parent_fp128,
                        self_node_u32,
                        next_depth,
                        label.clone(),
                        next_state.clone(),
                    );
                }
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    quick,
                );
                return DispatchOutcome::Aborted;
            }
        }
        if plan.nodes.len() > 1
            && let Err(err) =
                check_state_encodable_with_lazy_fallback(&next_state, plan.resolved.view.is_some())
        {
            if !check_pre_exit_invariants(
                plan,
                eval,
                ctx,
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                parent_depth,
                pre_exit_states,
            ) {
                return DispatchOutcome::Aborted;
            }
            if step_exit.triggered_locally() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return DispatchOutcome::StopClean;
            }
            report_transition_error(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                label,
                next_state,
                &err,
            );
            return DispatchOutcome::Aborted;
        }
        if plan.track_liveness {
            local_liveness_edges.push(LocalLivenessEdge {
                src_fp128: parent_fp128,
                dst_fp128: next_fp,
                action_label: label.clone(),
                concrete_dst: concrete_dst_opt,
            });
        }
        if !flush_dirty_registers(ctx, shared, peer_clients, rt_handle) {
            return DispatchOutcome::Aborted;
        }
        if is_new {
            shared.enqueue_local_admitted(next_fp, next_depth, next_state);
        }
        return DispatchOutcome::Local;
    }

    if plan.dump_cfg.is_some() {
        shared.record_dump_node(next_fp, next_state.clone(), false);
    }
    let mut remote_inv_checked = already_checked_inv;
    let check_remote_inv = has_invs && !remote_inv_checked;
    if check_remote_inv {
        if step_dispatched_remote.contains(&next_fp)
            || is_remote_candidate_inv_checked(peer_clients, rt_handle, next_fp, owner)
        {
            remote_inv_checked = true;
        } else {
            let fp_seed = next_state.fingerprint128().unwrap_or(0);
            let distinct_now = i64::try_from(shared.distinct_count.load(Ordering::Relaxed))
                .unwrap_or(i64::MAX)
                .max(1);
            let max_d = shared.max_depth.load(Ordering::Relaxed).max(parent_depth);
            let queue_now =
                i64::try_from(shared.queue_len.load(Ordering::Relaxed)).unwrap_or(i64::MAX);
            let _cand_scope = TlcScopeGuard::push(TlcScopeState {
                level: i64::from(next_depth),
                diameter: i64::from(max_d).saturating_add(2),
                distinct: distinct_now,
                queue: queue_now,
                rng_state: Some(mix_state_rng_seed(ctx.rng_seed(), fp_seed, 0xA5A5_5A5A_u64)),
            });
            let child_trace_prov = ClusterTraceProvider {
                shared,
                peer_clients,
                rt_handle,
                base_fp128: parent_fp128,
                extra_child: Some((label.clone(), &next_state)),
                incoming: Some(TlcActionInfo {
                    name: label.split(" line ").next().unwrap_or("").to_owned(),
                    span: None,
                    context: None,
                }),
                outgoing: None,
            };
            let child_trace_guard = TlcTraceGuard::push(&child_trace_prov);
            let inv_exit_before = current_thread_tlc_exit_epoch();
            if plan.continue_on_error {
                let (vs, fatal) = check_state_invariants_all(
                    eval,
                    ctx,
                    &plan.checks,
                    &next_state,
                    next_depth,
                    &[],
                );
                drop(child_trace_guard);
                if current_thread_tlc_exit_epoch() != inv_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    return DispatchOutcome::StopClean;
                }
                for v in vs {
                    report_continue_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        &label,
                        &next_state,
                        v,
                    );
                }
                if let Some(mut f) = fatal {
                    if step_exit.triggered_locally() {
                        if !check_pre_exit_invariants(
                            plan,
                            eval,
                            ctx,
                            shared,
                            peer_clients,
                            rt_handle,
                            parent_fp128,
                            parent_depth,
                            pre_exit_states,
                        ) {
                            return DispatchOutcome::Aborted;
                        }
                        trigger_cluster_exit(shared, peer_clients, rt_handle);
                        return DispatchOutcome::StopClean;
                    }
                    if !step_dispatched_remote.contains(&next_fp)
                        && !is_remote_candidate_visited(peer_clients, rt_handle, next_fp, owner)
                    {
                        shared.distinct_count.fetch_add(1, Ordering::SeqCst);
                    }
                    if plan.checkpoint_dir.is_some() {
                        shared.record_checkpoint_extra_node(
                            next_fp,
                            parent_fp128,
                            self_node_u32,
                            next_depth,
                            label.clone(),
                            next_state.clone(),
                        );
                    }
                    if is_inv_type_err_violation(&f) {
                        step_dispatched_remote.insert(next_fp);
                        if let Some(mut first) = pending_inv_err.take() {
                            if let Violation::EvalFailure { exit_code, .. } = &mut first.violation {
                                *exit_code = 75;
                            }
                            if !check_pre_exit_invariants(
                                plan,
                                eval,
                                ctx,
                                shared,
                                peer_clients,
                                rt_handle,
                                parent_fp128,
                                parent_depth,
                                pre_exit_states,
                            ) {
                                return DispatchOutcome::Aborted;
                            }
                            report_lazy_transition_violation(
                                shared,
                                peer_clients,
                                rt_handle,
                                parent_fp128,
                                plan.node_id,
                                first.label,
                                first.state,
                                first.violation,
                            );
                            return DispatchOutcome::Aborted;
                        }
                        if let Violation::EvalFailure { exit_code, .. } = &mut f {
                            *exit_code = 255;
                        }
                        *pending_inv_err = Some(PendingInvErr {
                            label,
                            state: next_state,
                            violation: f,
                        });
                        return DispatchOutcome::PendingInvErr;
                    }
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    report_lazy_transition_violation(
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        plan.node_id,
                        label,
                        next_state,
                        f,
                    );
                    return DispatchOutcome::Aborted;
                }
            } else if let Some(inv_quick) =
                check_state_invariants(eval, ctx, &plan.checks, &next_state, next_depth, &[])
            {
                drop(child_trace_guard);
                if current_thread_tlc_exit_epoch() != inv_exit_before {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    return DispatchOutcome::StopClean;
                }
                if step_exit.triggered_locally() {
                    if !check_pre_exit_invariants(
                        plan,
                        eval,
                        ctx,
                        shared,
                        peer_clients,
                        rt_handle,
                        parent_fp128,
                        parent_depth,
                        pre_exit_states,
                    ) {
                        return DispatchOutcome::Aborted;
                    }
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                if !step_dispatched_remote.contains(&next_fp)
                    && !is_remote_candidate_visited(peer_clients, rt_handle, next_fp, owner)
                {
                    shared.distinct_count.fetch_add(1, Ordering::SeqCst);
                }
                if plan.checkpoint_dir.is_some() {
                    shared.record_checkpoint_extra_node(
                        next_fp,
                        parent_fp128,
                        self_node_u32,
                        next_depth,
                        label.clone(),
                        next_state.clone(),
                    );
                }
                if is_inv_type_err_violation(&inv_quick) {
                    *pending_inv_err = Some(PendingInvErr {
                        label,
                        state: next_state,
                        violation: inv_quick,
                    });
                    return DispatchOutcome::PendingInvErr;
                }
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                report_lazy_transition_violation(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    inv_quick,
                );
                return DispatchOutcome::Aborted;
            } else {
                drop(child_trace_guard);
            }
            if ctx.tlc_exit_requested() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
            }
            remote_inv_checked = true;
        }
    }
    if !plan.checks.action_props.is_empty()
        && let Some(quick) = check_action_props(
            eval,
            ctx,
            &plan.checks.action_props,
            parent_state,
            &next_state,
            &[],
        )
    {
        if plan.continue_on_error && matches!(quick, Violation::ActionProperty { .. }) {
            report_continue_transition_violation(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                &label,
                &next_state,
                quick,
            );
        } else {
            if !check_pre_exit_invariants(
                plan,
                eval,
                ctx,
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                parent_depth,
                pre_exit_states,
            ) {
                return DispatchOutcome::Aborted;
            }
            if step_exit.triggered_locally() {
                trigger_cluster_exit(shared, peer_clients, rt_handle);
                return DispatchOutcome::StopClean;
            }
            report_lazy_transition_violation(
                shared,
                peer_clients,
                rt_handle,
                parent_fp128,
                plan.node_id,
                label,
                next_state,
                quick,
            );
            return DispatchOutcome::Aborted;
        }
    }

    let cctx = shared.codec_ctx();
    let encoded_state =
        match encode_state_with_ctx_opt(&next_state, &cctx, plan.resolved.view.is_some()) {
            Ok(bytes) => bytes,
            Err(err) => {
                if !check_pre_exit_invariants(
                    plan,
                    eval,
                    ctx,
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    parent_depth,
                    pre_exit_states,
                ) {
                    return DispatchOutcome::Aborted;
                }
                if step_exit.triggered_locally() {
                    trigger_cluster_exit(shared, peer_clients, rt_handle);
                    return DispatchOutcome::StopClean;
                }
                report_transition_error(
                    shared,
                    peer_clients,
                    rt_handle,
                    parent_fp128,
                    plan.node_id,
                    label,
                    next_state,
                    &err,
                );
                return DispatchOutcome::Aborted;
            }
        };
    if plan.track_liveness {
        local_liveness_edges.push(LocalLivenessEdge {
            src_fp128: parent_fp128,
            dst_fp128: next_fp,
            action_label: label.clone(),
            concrete_dst: concrete_dst_opt,
        });
    }
    if !flush_dirty_registers(ctx, shared, peer_clients, rt_handle) {
        return DispatchOutcome::Aborted;
    }
    route_remote_state(
        shared,
        outbound_txs,
        owner,
        OutgoingItem {
            fp128: next_fp,
            parent_fp128,
            parent_node: self_node_u32,
            depth: next_depth,
            action_label: label,
            encoded_state,
            skip_enqueue: false,
            inv_checked: remote_inv_checked,
            register_updates: Vec::new(),
        },
    );
    DispatchOutcome::Remote {
        fp128: next_fp,
        owner,
        inv_checked: remote_inv_checked,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn report_transition_error(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    node_id: usize,
    action_label: String,
    next_state: State,
    err: &EvalError,
) {
    if let Some(mut trace) =
        reconstruct_trace_sync(shared, peer_clients, rt_handle, parent_fp128, node_id)
    {
        trace.push(TraceState {
            action_label,
            state: next_state,
        });
        let v = eval_error_to_violation(err, 75, 14, false, trace);
        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_state_on_worker(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    fp128: u128,
    depth: u32,
    state: &State,
) -> Option<Violation> {
    let quick = check_state_invariants(eval, ctx, checks, state, depth, &[])?;
    let trace = reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, shared.node_id)?;
    Some(bind_violation_trace(quick, trace))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn report_lazy_transition_violation(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    node_id: usize,
    label: String,
    next_state: State,
    quick: Violation,
) {
    if let Some(mut trace) =
        reconstruct_trace_sync(shared, peer_clients, rt_handle, parent_fp128, node_id)
    {
        trace.push(TraceState {
            action_label: label,
            state: next_state,
        });
        let v = bind_violation_trace(quick, trace);
        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
    }
}

fn bind_violation_trace(quick: Violation, trace: Vec<TraceState>) -> Violation {
    match quick {
        Violation::Invariant { name, in_init, .. } => Violation::Invariant {
            name,
            in_init,
            trace,
        },
        Violation::ActionProperty {
            label,
            span,
            in_init,
            ..
        } => Violation::ActionProperty {
            label,
            span,
            in_init,
            trace,
        },
        Violation::AssertFailure {
            exit_code,
            message,
            in_init,
            ..
        } => Violation::AssertFailure {
            exit_code,
            message,
            trace,
            in_init,
        },
        Violation::EvalFailure {
            exit_code, message, ..
        } => Violation::EvalFailure {
            exit_code,
            message,
            trace,
        },
        other => other,
    }
}

pub(crate) fn route_remote_state(
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    owner: usize,
    item: OutgoingItem,
) {
    let Some(tx) = outbound_txs[owner].as_ref() else {
        return;
    };
    shared.sent_count.fetch_add(1, Ordering::SeqCst);
    if tx.blocking_send(item).is_err() {
        // Channel closed only on abort/shutdown.
    }
}

fn format_action_label(
    action_name: Option<&str>,
    span: Option<Span>,
    module_names: &[String],
) -> String {
    match (action_name, span) {
        (Some(name), Some(sp)) => format!("{name} {}", sp.format_tlc(module_names)),
        (Some(name), None) => name.to_owned(),
        (None, Some(sp)) => format!("Action {}", sp.format_tlc(module_names)),
        (None, None) => "Action".to_owned(),
    }
}

pub(crate) fn eval_error_to_violation(
    err: &EvalError,
    eval_exit: i32,
    assert_exit: i32,
    in_init: bool,
    trace: Vec<TraceState>,
) -> Violation {
    match &err.kind {
        EvalErrorKind::AssertFailed { message } => Violation::AssertFailure {
            exit_code: assert_exit,
            message: message.clone(),
            trace,
            in_init,
        },
        EvalErrorKind::UnsupportedTemporal { .. } | EvalErrorKind::UnderspecifiedInit { .. } => {
            Violation::EvalFailure {
                exit_code: 255,
                message: err.message(),
                trace: Vec::new(),
            }
        }
        _ if err.liveness_is_runtime_err => Violation::EvalFailure {
            exit_code: 255,
            message: err.message(),
            trace,
        },
        EvalErrorKind::TypeError { message }
            if eval_exit == 77
                && (message.starts_with("Attempted to compare ")
                    || message.starts_with("Attempted to check equality of ")) =>
        {
            Violation::EvalFailure {
                exit_code: 75,
                message: err.message(),
                trace,
            }
        }
        _ => Violation::EvalFailure {
            exit_code: eval_exit,
            message: err.message(),
            trace,
        },
    }
}

pub(crate) struct ClusterInitTraceProvider<'a> {
    pub(crate) state: &'a State,
}

impl TlcTraceProvider for ClusterInitTraceProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        Ok(vec![TraceState {
            action_label: INIT_LABEL.to_owned(),
            state: self.state.clone(),
        }])
    }

    fn current_action(&self, primed: bool) -> Option<TlcActionInfo> {
        if primed {
            None
        } else {
            Some(TlcActionInfo {
                name: INIT_LABEL.to_owned(),
                span: None,
                context: None,
            })
        }
    }
}

pub(crate) struct ClusterTraceProvider<'a> {
    pub(crate) shared: &'a Arc<SharedNodeState>,
    pub(crate) peer_clients: &'a [Option<ClusterServiceClient<Channel>>],
    pub(crate) rt_handle: &'a tokio::runtime::Handle,
    pub(crate) base_fp128: u128,
    pub(crate) extra_child: Option<(String, &'a State)>,
    pub(crate) incoming: Option<TlcActionInfo>,
    pub(crate) outgoing: Option<TlcActionInfo>,
}

impl TlcTraceProvider for ClusterTraceProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        struct EmptyTraceProvider;
        impl TlcTraceProvider for EmptyTraceProvider {
            fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
                Ok(Vec::new())
            }
        }
        let _stop = TlcTraceGuard::push(&EmptyTraceProvider);
        let mut tr = reconstruct_trace_sync(
            self.shared,
            self.peer_clients,
            self.rt_handle,
            self.base_fp128,
            self.shared.node_id,
        )
        .unwrap_or_default();
        if let Some((lbl, st)) = &self.extra_child {
            tr.push(TraceState {
                action_label: lbl.clone(),
                state: (*st).clone(),
            });
        }
        Ok(tr)
    }

    fn current_action(&self, primed: bool) -> Option<TlcActionInfo> {
        if primed {
            self.outgoing.clone()
        } else if self.incoming.is_some() {
            self.incoming.clone()
        } else {
            let lbl = if let Some((lbl, _)) = &self.extra_child {
                lbl.clone()
            } else {
                self.shared.lookup_parent(self.base_fp128)?.2
            };
            let name = lbl.split(" line ").next().unwrap_or(&lbl).trim().to_owned();
            Some(TlcActionInfo {
                name,
                span: None,
                context: None,
            })
        }
    }
}

pub(crate) fn reconstruct_trace_sync(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    anchor_fp128: u128,
    anchor_node: usize,
) -> Option<Vec<TraceState>> {
    match rt_handle.block_on(reconstruct_trace_async(
        shared,
        peer_clients,
        anchor_fp128,
        u32::try_from(anchor_node).unwrap_or(u32::MAX),
    )) {
        Ok(trace) => Some(trace),
        Err(msg) => {
            if !shared.is_stopped() && !shared.has_recorded_violation() {
                let mut rx = shared.subscribe_shutdown();
                rt_handle.block_on(async {
                    tokio::select! {
                        () = wait_for_shutdown(&mut rx) => {}
                        () = tokio::time::sleep(Duration::from_secs(2)) => {}
                    }
                });
                if !shared.is_stopped() && !shared.has_recorded_violation() {
                    shared.set_fatal_error(msg);
                }
            }
            None
        }
    }
}

async fn reconstruct_trace_async(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    anchor_fp128: u128,
    anchor_node: u32,
) -> Result<Vec<TraceState>, String> {
    let mut rev_trace = Vec::new();
    let mut seen_fps = HashSet::new();
    let mut cur_fp = anchor_fp128;
    let mut cur_node = anchor_node;

    while cur_node != u32::MAX {
        if !seen_fps.insert(cur_fp) {
            return Err(format!(
                "Cycle detected in parent_map during trace reconstruction at fp=0x{cur_fp:032x}"
            ));
        }
        let node_idx = usize::try_from(cur_node).map_err(|_| "node index overflow".to_owned())?;
        let (parent_fp, parent_node, action_label, state) = if node_idx == shared.node_id {
            shared
                .lookup_parent(cur_fp)
                .ok_or_else(|| format!("Missing local parent entry for fp=0x{cur_fp:032x}"))?
        } else {
            let mut client = peer_clients
                .get(node_idx)
                .and_then(Clone::clone)
                .ok_or_else(|| format!("Missing peer client {node_idx} for FetchParent"))?;
            let (fp_lo, fp_hi) = split_fp128(cur_fp);
            let resp = client
                .fetch_parent(ParentRequest {
                    fp128_lo: fp_lo,
                    fp128_hi: fp_hi,
                })
                .await
                .map_err(|e| format!("FetchParent RPC to node {node_idx} failed: {e}"))?
                .into_inner();
            if !resp.found {
                return Err(format!(
                    "Node {node_idx} missing parent entry for fp=0x{cur_fp:032x}"
                ));
            }
            let st = decode_state_with_ctx(&resp.encoded_state, &shared.codec_ctx())
                .map_err(|e| format!("Failed to decode parent state: {e}"))?;
            (
                join_fp128(resp.parent_fp128_lo, resp.parent_fp128_hi),
                resp.parent_node,
                resp.action_label,
                st,
            )
        };
        rev_trace.push(TraceState {
            action_label,
            state,
        });
        cur_fp = parent_fp;
        cur_node = parent_node;
    }

    rev_trace.reverse();
    Ok(rev_trace)
}

pub(crate) fn trigger_cluster_exit(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    shared.mark_exit_requested();
    let mut broadcasted = shared
        .exit_broadcast_done
        .lock()
        .expect("exit_broadcast_done lock poisoned");
    if !*broadcasted {
        rt_handle.block_on(broadcast_exit_async(shared, peer_clients));
        *broadcasted = true;
    }
}

async fn broadcast_exit_async(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
) {
    let mut joins = tokio::task::JoinSet::new();
    for (idx, client_opt) in peer_clients.iter().enumerate() {
        if idx == shared.node_id {
            continue;
        }
        let Some(mut client) = client_opt.clone() else {
            continue;
        };
        joins.spawn(async move {
            let _ =
                tokio::time::timeout(Duration::from_secs(2), client.request_exit(Empty {})).await;
        });
    }
    while joins.join_next().await.is_some() {}
}

async fn poll_all_nodes_best_effort(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
) -> ClusterTotals {
    let mut snapshots = Vec::with_capacity(peer_clients.len());
    for (idx, client_opt) in peer_clients.iter().enumerate() {
        if idx == shared.node_id {
            snapshots.push(shared.snapshot());
            continue;
        }
        let Some(mut client) = client_opt.clone() else {
            continue;
        };
        if let Ok(Ok(resp)) = tokio::time::timeout(
            Duration::from_millis(200),
            client.query_quiescence(QuiescenceProbe {
                epoch: 0,
                finalize: false,
                ..QuiescenceProbe::default()
            }),
        )
        .await
        {
            let r = resp.into_inner();
            snapshots.push(NodeSnapshot {
                node_id: usize::try_from(r.node_id).unwrap_or(idx),
                sent_count: r.sent_count,
                recv_count: r.recv_count,
                active_workers: r.active_workers,
                distinct_count: r.distinct_count,
                generated_count: r.generated_count,
                max_depth: r.max_depth,
                aborted: r.aborted,
                checked_count: r.checked_count,
                queue_left: r.queue_left,
                graceful_exit: r.graceful_exit,
            });
        }
    }
    snapshots_to_totals(&snapshots)
}

async fn claim_and_broadcast_violation_with_totals_async(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    violation: &Violation,
    precomputed_totals: Option<ClusterTotals>,
) {
    if shared
        .reporting_claimed
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let totals = match precomputed_totals {
        Some(t) => t,
        None if peer_clients.len() > 1 => poll_all_nodes_best_effort(shared, peer_clients).await,
        None => snapshots_to_totals(&[shared.snapshot()]),
    };
    {
        let mut slot = shared
            .final_totals
            .lock()
            .expect("final_totals lock poisoned");
        if slot.is_none() {
            *slot = Some(totals);
        }
    }
    let notice = violation_to_notice(
        shared.node_id,
        violation,
        &shared.codec_ctx(),
        shared.allow_lazy_state_wire.load(Ordering::Relaxed),
        Some(&totals),
    );
    let is_first = {
        let mut slot = shared.violation.lock().expect("violation lock poisoned");
        if slot.is_none() {
            *slot = Some(RecordedViolation {
                local: Some(violation.clone()),
                notice: notice.clone(),
            });
            true
        } else {
            false
        }
    };
    if is_first {
        broadcast_notice_async(shared, peer_clients, notice, None).await;
    }
    shared.mark_aborted();
    shared.trigger_shutdown();
}

pub(crate) fn claim_and_broadcast_violation(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    violation: &Violation,
) {
    mark_local_violation_raised();
    rt_handle.block_on(claim_and_broadcast_violation_with_totals_async(
        shared,
        peer_clients,
        violation,
        None,
    ));
}

async fn broadcast_continue_violation_async(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    violation: &Violation,
) {
    if !shared.record_continue_violation(violation.clone()) {
        return;
    }
    if peer_clients.len() <= 1 {
        return;
    }
    let mut notice = violation_to_notice(
        shared.node_id,
        violation,
        &shared.codec_ctx(),
        shared.allow_lazy_state_wire.load(Ordering::Relaxed),
        None,
    );
    notice.keep_running = true;
    broadcast_notice_async(shared, peer_clients, notice, Some(Duration::from_secs(2))).await;
}

fn record_and_broadcast_continue_violation(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    violation: &Violation,
) {
    if !shared.record_continue_violation(violation.clone()) {
        return;
    }
    if peer_clients.len() > 1 {
        let mut notice = violation_to_notice(
            shared.node_id,
            violation,
            &shared.codec_ctx(),
            shared.allow_lazy_state_wire.load(Ordering::Relaxed),
            None,
        );
        notice.keep_running = true;
        rt_handle.block_on(broadcast_notice_async(
            shared,
            peer_clients,
            notice,
            Some(Duration::from_secs(2)),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn report_continue_transition_violation(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    node_id: usize,
    label: &str,
    next_state: &State,
    quick: Violation,
) {
    if shared.has_continue_violation(&quick) {
        return;
    }
    if let Some(mut trace) =
        reconstruct_trace_sync(shared, peer_clients, rt_handle, parent_fp128, node_id)
    {
        trace.push(TraceState {
            action_label: label.to_owned(),
            state: next_state.clone(),
        });
        let full = bind_violation_trace(quick, trace);
        record_and_broadcast_continue_violation(shared, peer_clients, rt_handle, &full);
    }
}

async fn broadcast_notice_async(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    notice: ViolationNotice,
    per_peer_timeout: Option<Duration>,
) {
    let mut joins = tokio::task::JoinSet::new();
    let attempt_timeout = per_peer_timeout.unwrap_or(Duration::from_secs(2));
    for (idx, client_opt) in peer_clients.iter().enumerate() {
        if idx == shared.node_id {
            continue;
        }
        let Some(client) = client_opt.clone() else {
            continue;
        };
        let n = notice.clone();
        joins.spawn(async move {
            let mut backoff = Duration::from_millis(20);
            for attempt in 0..5u8 {
                let mut c = client.clone();
                match tokio::time::timeout(attempt_timeout, c.report_violation(n.clone())).await {
                    Ok(Ok(_)) => return,
                    Ok(Err(st)) if st.code() == tonic::Code::InvalidArgument => return,
                    Ok(Err(_)) | Err(_) => {
                        if attempt + 1 < 5 {
                            tokio::time::sleep(backoff).await;
                            backoff = (backoff * 2).min(Duration::from_millis(200));
                        }
                    }
                }
            }
        });
    }
    while joins.join_next().await.is_some() {}
}

pub(crate) fn maybe_broadcast_fatal_error(
    node_id: usize,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    if shared.has_recorded_violation() {
        return;
    }
    let Some(fatal_msg) = shared
        .fatal_error
        .lock()
        .expect("fatal_error lock poisoned")
        .clone()
    else {
        return;
    };
    let fatal_notice = ViolationNotice {
        origin_node: u32::try_from(node_id).unwrap_or(u32::MAX),
        kind: ViolationKind::Unspecified as i32,
        message: fatal_msg,
        ..ViolationNotice::default()
    };
    rt_handle.block_on(broadcast_notice_async(
        shared,
        peer_clients,
        fatal_notice,
        Some(Duration::from_millis(500)),
    ));
}

fn violation_to_notice(
    origin_node: usize,
    violation: &Violation,
    cctx: &CodecEvalCtx<'_>,
    allow_lazy_state_wire: bool,
    totals: Option<&ClusterTotals>,
) -> ViolationNotice {
    let origin = u32::try_from(origin_node).unwrap_or(u32::MAX);
    let mut notice = ViolationNotice {
        origin_node: origin,
        anchor_node: u32::MAX,
        ..ViolationNotice::default()
    };
    if let Some(t) = totals {
        notice.has_stats = true;
        notice.stats_distinct = t.distinct_count;
        notice.stats_generated = t.generated_count;
        notice.stats_max_depth = t.max_depth;
        notice.stats_checked = t.checked_count;
        notice.stats_queue_left = t.queue_left;
    }
    match violation {
        Violation::AssumptionFalse { span } => {
            notice.kind = ViolationKind::AssumptionFalse as i32;
            apply_span_to_notice(&mut notice, Some(*span));
        }
        Violation::AssumptionEvalError { span, message } => {
            notice.kind = ViolationKind::AssumptionEvalError as i32;
            notice.message.clone_from(message);
            apply_span_to_notice(&mut notice, Some(*span));
        }
        Violation::Deadlock { trace } => {
            notice.kind = ViolationKind::Deadlock as i32;
            notice.tail = encode_trace_items(trace, cctx, allow_lazy_state_wire);
        }
        Violation::Invariant {
            name,
            in_init,
            trace,
        } => {
            notice.kind = ViolationKind::Invariant as i32;
            notice.name_or_label.clone_from(name);
            notice.in_init = *in_init;
            notice.tail = encode_trace_items(trace, cctx, allow_lazy_state_wire);
        }
        Violation::ActionProperty {
            label,
            span,
            in_init,
            trace,
        } => {
            notice.kind = ViolationKind::ActionProperty as i32;
            notice.name_or_label.clone_from(label);
            notice.in_init = *in_init;
            apply_span_to_notice(&mut notice, *span);
            notice.tail = encode_trace_items(trace, cctx, allow_lazy_state_wire);
        }
        Violation::AssertFailure {
            exit_code,
            message,
            trace,
            in_init,
        } => {
            notice.kind = ViolationKind::AssertFailure as i32;
            notice.exit_code = *exit_code;
            notice.message.clone_from(message);
            notice.in_init = *in_init;
            notice.tail = encode_trace_items(trace, cctx, allow_lazy_state_wire);
        }
        Violation::EvalFailure {
            exit_code,
            message,
            trace,
        } => {
            notice.kind = ViolationKind::EvalFailure as i32;
            notice.exit_code = *exit_code;
            notice.message.clone_from(message);
            notice.tail = encode_trace_items(trace, cctx, allow_lazy_state_wire);
        }
        Violation::Temporal {
            names,
            trace,
            loop_start,
            loop_action_label,
        } => {
            notice.kind = ViolationKind::Temporal as i32;
            notice.temporal_names.clone_from(names);
            notice.has_loop_start = loop_start.is_some();
            notice.loop_start = loop_start.and_then(|u| u32::try_from(u).ok()).unwrap_or(0);
            notice.has_loop_action_label = loop_action_label.is_some();
            if let Some(lbl) = loop_action_label {
                notice.loop_action_label.clone_from(lbl);
            }
            notice.tail = encode_trace_items(trace, cctx, allow_lazy_state_wire);
        }
    }
    notice
}

fn apply_span_to_notice(notice: &mut ViolationNotice, span: Option<Span>) {
    if let Some(sp) = span {
        notice.has_span = true;
        notice.span_module = u32::from(sp.module.0);
        notice.span_start_line = sp.start_line;
        notice.span_start_col = sp.start_col;
        notice.span_end_line = sp.end_line;
        notice.span_end_col = sp.end_col;
    }
}

fn extract_span_from_notice(notice: &ViolationNotice) -> Option<Span> {
    if !notice.has_span {
        return None;
    }
    Some(Span::new(
        ModuleId(u16::try_from(notice.span_module).unwrap_or(0)),
        notice.span_start_line,
        notice.span_start_col,
        notice.span_end_line,
        notice.span_end_col,
    ))
}

fn encode_trace_items(
    trace: &[TraceState],
    cctx: &CodecEvalCtx<'_>,
    allow_lazy_state_wire: bool,
) -> Vec<TraceItem> {
    let mut out = Vec::with_capacity(trace.len());
    for step in trace {
        let Ok(encoded_state) = encode_state_with_ctx_opt(&step.state, cctx, allow_lazy_state_wire)
        else {
            // Unencodable states (e.g. infinite LazySets without VIEW, or SetPred without wire
            // representation) cannot be sent over gRPC, while origin_node preserves the local trace.
            break;
        };
        out.push(TraceItem {
            action_label: step.action_label.clone(),
            encoded_state,
        });
    }
    out
}

fn decode_trace_items(
    items: &[TraceItem],
    cctx: &CodecEvalCtx<'_>,
) -> Result<Vec<TraceState>, String> {
    let mut trace = Vec::with_capacity(items.len());
    for item in items {
        let state = decode_state_with_ctx(&item.encoded_state, cctx)
            .map_err(|e| format!("Failed to decode trace item state: {e}"))?;
        trace.push(TraceState {
            action_label: item.action_label.clone(),
            state,
        });
    }
    Ok(trace)
}

fn violation_from_notice_fields(notice: ViolationNotice, trace: Vec<TraceState>) -> Violation {
    let span = extract_span_from_notice(&notice);
    let kind = ViolationKind::try_from(notice.kind).unwrap_or(ViolationKind::Unspecified);
    match kind {
        ViolationKind::AssumptionFalse => Violation::AssumptionFalse {
            span: span.unwrap_or_default(),
        },
        ViolationKind::AssumptionEvalError => Violation::AssumptionEvalError {
            span: span.unwrap_or_default(),
            message: notice.message,
        },
        ViolationKind::Deadlock => Violation::Deadlock { trace },
        ViolationKind::Invariant => Violation::Invariant {
            name: notice.name_or_label,
            in_init: notice.in_init,
            trace,
        },
        ViolationKind::ActionProperty => Violation::ActionProperty {
            label: notice.name_or_label,
            span,
            in_init: notice.in_init,
            trace,
        },
        ViolationKind::AssertFailure => Violation::AssertFailure {
            exit_code: notice.exit_code,
            message: notice.message,
            trace,
            in_init: notice.in_init,
        },
        ViolationKind::Temporal => Violation::Temporal {
            names: notice.temporal_names,
            trace,
            loop_start: notice
                .has_loop_start
                .then(|| usize::try_from(notice.loop_start).unwrap_or(usize::MAX)),
            loop_action_label: notice
                .has_loop_action_label
                .then_some(notice.loop_action_label),
        },
        ViolationKind::EvalFailure | ViolationKind::Unspecified => Violation::EvalFailure {
            exit_code: notice.exit_code,
            message: notice.message,
            trace,
        },
    }
}

fn decode_violation_notice(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    notice: ViolationNotice,
) -> Result<Violation, String> {
    let mut trace = if notice.anchor_node == u32::MAX {
        Vec::new()
    } else {
        let anchor_fp = join_fp128(notice.anchor_fp128_lo, notice.anchor_fp128_hi);
        match rt_handle.block_on(reconstruct_trace_async(
            shared,
            peer_clients,
            anchor_fp,
            notice.anchor_node,
        )) {
            Ok(t) => t,
            Err(_) if peer_clients.is_empty() && shared.is_stopped() => Vec::new(),
            Err(e) => return Err(e),
        }
    };
    let tail = decode_trace_items(&notice.tail, &shared.codec_ctx())?;
    trace.extend(tail);
    Ok(violation_from_notice_fields(notice, trace))
}

pub(crate) fn finalize_outcome(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    started: Instant,
) -> CheckOutcome {
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let final_totals_opt = *shared
        .final_totals
        .lock()
        .expect("final_totals lock poisoned");
    let coverage = shared
        .final_coverage
        .lock()
        .expect("final_coverage lock poisoned")
        .clone();
    let dfid_mode = shared.dfid_mode.load(Ordering::Relaxed);
    let recovered = *shared
        .recovered_info
        .lock()
        .expect("recovered_info lock poisoned");
    let stats = if let Some(totals) = final_totals_opt {
        CheckStats {
            states_generated: totals.generated_count,
            distinct_states: totals.distinct_count,
            queue_left: usize::try_from(totals.queue_left).unwrap_or(usize::MAX),
            max_depth: usize::try_from(totals.max_depth).unwrap_or(usize::MAX),
            states_checked: totals.checked_count,
            duration_ms,
            dfid_mode,
            recovered,
            coverage,
        }
    } else {
        let mut s = shared.local_stats(duration_ms);
        s.dfid_mode = dfid_mode;
        s.recovered = recovered;
        s.coverage = coverage;
        s
    };
    let prior_violations = shared
        .continue_violations
        .lock()
        .expect("continue_violations lock poisoned")
        .0
        .clone();

    let recorded_opt = shared
        .violation
        .lock()
        .expect("violation lock poisoned")
        .clone();
    if let Some(recorded) = recorded_opt {
        if let Some(local_v) = recorded.local {
            return outcome_with_prior(&prior_violations, local_v, stats);
        }
        return match decode_violation_notice(shared, peer_clients, rt_handle, recorded.notice) {
            Ok(violation) => outcome_with_prior(&prior_violations, violation, stats),
            Err(err) => CheckOutcome::ConfigError(err),
        };
    }

    if let Some(err) = shared
        .fatal_error
        .lock()
        .expect("fatal_error lock poisoned")
        .clone()
    {
        return CheckOutcome::ConfigError(err);
    }

    if shared.aborted.load(Ordering::SeqCst) && !shared.finished.load(Ordering::SeqCst) {
        return CheckOutcome::ConfigError(
            "Cluster run aborted before reaching quiescence".to_owned(),
        );
    }

    if !prior_violations.is_empty() {
        return CheckOutcome::CompletedWithViolations(prior_violations, stats);
    }

    CheckOutcome::Success(stats)
}

#[allow(clippy::too_many_lines)]
fn run_dfid_with_runtime(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
    max_depth: usize,
) -> CheckOutcome {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            return CheckOutcome::ConfigError(format!(
                "Failed to create tokio cluster runtime: {e}"
            ));
        }
    };

    let started = Instant::now();
    let intern = ctx.intern().clone();
    let vocab_hash = intern.vocab_hash();
    let static_str_count = u16::try_from(intern.str_count()).unwrap_or(u16::MAX);
    let spec_arc = Arc::new(eval.spec().clone());
    let snap_ctx = SnapshotEvalContext::from_ctx(&spec_arc, ctx);
    let shared = Arc::new(SharedNodeState::with_context(
        plan.nodes.len(),
        plan.node_id,
        vocab_hash,
        plan.config_hash,
        intern,
        static_str_count,
        Some(spec_arc),
        Some(snap_ctx),
        false,
    ));
    shared.dfid_mode.store(true, Ordering::SeqCst);
    shared
        .allow_lazy_state_wire
        .store(plan.resolved.view.is_some(), Ordering::Relaxed);

    let tokio_listener = match rt.block_on(async { TokioTcpListener::from_std(listener) }) {
        Ok(l) => l,
        Err(e) => {
            return CheckOutcome::ConfigError(format!("Failed to adopt cluster TCP listener: {e}"));
        }
    };

    let server_task = spawn_cluster_server(&rt, &shared, tokio_listener);
    let peer_clients = match rt.block_on(handshake_all_peers(plan, &shared, opts.handshake_timeout))
    {
        Ok(clients) => clients,
        Err(err_msg) => {
            shared.workers_done.store(true, Ordering::SeqCst);
            shared.mark_aborted();
            if shared.hold_server_open.load(Ordering::SeqCst)
                && !shared.finished.load(Ordering::SeqCst)
                && (shared.has_recorded_violation() || shared.has_any_continue_violation())
            {
                shared.trigger_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(30), server_task).await
                });
            } else {
                shared.trigger_full_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(2), server_task).await
                });
            }
            if shared.has_recorded_violation()
                || shared.finished.load(Ordering::SeqCst)
                || shared.has_any_continue_violation()
            {
                return finalize_outcome(&shared, &[], rt.handle(), started);
            }
            return CheckOutcome::ConfigError(err_msg);
        }
    };

    let stats_to_totals = |st: &CheckStats| ClusterTotals {
        total_sent: 0,
        total_recv: 0,
        distinct_count: st.distinct_states,
        generated_count: st.states_generated,
        max_depth: u32::try_from(st.max_depth).unwrap_or(u32::MAX),
        checked_count: st.states_checked,
        queue_left: u64::try_from(st.queue_left).unwrap_or(u64::MAX),
    };

    let finalize_dfid_peers = |st: CheckStats| {
        let totals = stats_to_totals(&st);
        {
            let mut slot = shared
                .final_totals
                .lock()
                .expect("final_totals lock poisoned");
            *slot = Some(totals);
        }
        let has_coverage = st.coverage.is_some();
        let proto_cov: Vec<CoverageActionEntry> =
            st.coverage.as_ref().map_or_else(Vec::new, |cov| {
                cov.entries
                    .iter()
                    .filter(|e| e.name != "Init")
                    .map(|e| CoverageActionEntry {
                        name: e.name.clone(),
                        has_location: e.location.is_some(),
                        location: e.location.clone().unwrap_or_default(),
                        generated: e.generated,
                        distinct: e.distinct,
                    })
                    .collect()
            });
        let (init_generated, init_distinct) = st
            .coverage
            .as_ref()
            .and_then(|cov| cov.entries.iter().find(|e| e.name == "Init"))
            .map_or((0, 0), |e| (e.generated, e.distinct));
        if let Some(cov) = st.coverage {
            *shared
                .final_coverage
                .lock()
                .expect("final_coverage lock poisoned") = Some(cov);
        }
        rt.block_on(async {
            let mut joins = tokio::task::JoinSet::new();
            for (peer_id, client_opt) in peer_clients.iter().enumerate() {
                if peer_id == shared.node_id {
                    continue;
                }
                let Some(client) = client_opt.clone() else {
                    continue;
                };
                let probe = QuiescenceProbe {
                    epoch: 0,
                    finalize: true,
                    total_distinct: totals.distinct_count,
                    total_generated: totals.generated_count,
                    max_depth: totals.max_depth,
                    total_checked: totals.checked_count,
                    total_queue_left: totals.queue_left,
                    coverage: proto_cov.clone(),
                    init_generated,
                    init_distinct,
                    has_coverage,
                };
                joins.spawn(async move {
                    let mut backoff = Duration::from_millis(20);
                    for attempt in 0..5u8 {
                        let mut c = client.clone();
                        match tokio::time::timeout(
                            Duration::from_secs(2),
                            c.query_quiescence(probe.clone()),
                        )
                        .await
                        {
                            Ok(Ok(_)) => return,
                            Ok(Err(_)) | Err(_) => {
                                if attempt + 1 < 5 {
                                    tokio::time::sleep(backoff).await;
                                    backoff = (backoff * 2).min(Duration::from_millis(200));
                                }
                            }
                        }
                    }
                });
            }
            while joins.join_next().await.is_some() {}
        });
        shared.mark_finished();
        shared.trigger_full_shutdown();
    };

    if plan.node_id == 0 {
        if !check_assumes(eval, ctx, &shared, &peer_clients, rt.handle()) {
            shared.trigger_full_shutdown();
            let _ = rt.block_on(async {
                tokio::time::timeout(Duration::from_secs(2), server_task).await
            });
            return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
        }
        let outcome = if plan.resolved.is_assume_only {
            let st = CheckStats {
                duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                dfid_mode: true,
                ..CheckStats::default()
            };
            if let Some(v) = check_postcondition(eval, ctx, &plan.resolved, &st) {
                CheckOutcome::Violated(v, st)
            } else {
                CheckOutcome::Success(st)
            }
        } else {
            eistla_runtime::dfid::run_dfid(
                eval,
                ctx,
                &plan.run_cfg,
                &plan.resolved,
                &plan.checks,
                max_depth,
                &started,
            )
        };
        match outcome {
            CheckOutcome::Success(st) => {
                finalize_dfid_peers(st);
            }
            CheckOutcome::CompletedWithViolations(vs, st) => {
                for v in &vs {
                    rt.block_on(broadcast_continue_violation_async(
                        &shared,
                        &peer_clients,
                        v,
                    ));
                }
                finalize_dfid_peers(st);
            }
            CheckOutcome::Violated(v, st) => {
                let totals = stats_to_totals(&st);
                if let Some(cov) = st.coverage {
                    *shared
                        .final_coverage
                        .lock()
                        .expect("final_coverage lock poisoned") = Some(cov);
                }
                rt.block_on(claim_and_broadcast_violation_with_totals_async(
                    &shared,
                    &peer_clients,
                    &v,
                    Some(totals),
                ));
            }
            CheckOutcome::ViolatedWithPrior(prior, v, st) => {
                for pv in &prior {
                    rt.block_on(broadcast_continue_violation_async(
                        &shared,
                        &peer_clients,
                        pv,
                    ));
                }
                let totals = stats_to_totals(&st);
                if let Some(cov) = st.coverage {
                    *shared
                        .final_coverage
                        .lock()
                        .expect("final_coverage lock poisoned") = Some(cov);
                }
                rt.block_on(claim_and_broadcast_violation_with_totals_async(
                    &shared,
                    &peer_clients,
                    &v,
                    Some(totals),
                ));
            }
            CheckOutcome::ConfigError(msg) | CheckOutcome::ParseError(msg) => {
                shared.set_fatal_error(msg);
                maybe_broadcast_fatal_error(plan.node_id, &shared, &peer_clients, rt.handle());
            }
        }
        shared.trigger_full_shutdown();
        let _ =
            rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });
        return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
    }

    rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
    shared.trigger_full_shutdown();
    let _ = rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });
    finalize_outcome(&shared, &peer_clients, rt.handle(), started)
}

#[allow(clippy::too_many_lines)]
fn run_simulate_with_runtime(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            return CheckOutcome::ConfigError(format!(
                "Failed to create tokio cluster runtime: {e}"
            ));
        }
    };

    let started = Instant::now();
    let intern = ctx.intern().clone();
    let vocab_hash = intern.vocab_hash();
    let static_str_count = u16::try_from(intern.str_count()).unwrap_or(u16::MAX);
    let spec_arc = Arc::new(eval.spec().clone());
    let snap_ctx = SnapshotEvalContext::from_ctx(&spec_arc, ctx);
    let shared = Arc::new(SharedNodeState::with_context(
        plan.nodes.len(),
        plan.node_id,
        vocab_hash,
        plan.config_hash,
        intern,
        static_str_count,
        Some(spec_arc),
        Some(snap_ctx),
        false,
    ));

    let tokio_listener = match rt.block_on(async { TokioTcpListener::from_std(listener) }) {
        Ok(l) => l,
        Err(e) => {
            return CheckOutcome::ConfigError(format!("Failed to adopt cluster TCP listener: {e}"));
        }
    };

    let server_task = spawn_cluster_server(&rt, &shared, tokio_listener);
    let peer_clients = match rt.block_on(handshake_all_peers(plan, &shared, opts.handshake_timeout))
    {
        Ok(clients) => clients,
        Err(err_msg) => {
            shared.workers_done.store(true, Ordering::SeqCst);
            shared.mark_aborted();
            if shared.hold_server_open.load(Ordering::SeqCst)
                && !shared.finished.load(Ordering::SeqCst)
                && (shared.has_recorded_violation() || shared.has_any_continue_violation())
            {
                shared.trigger_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(30), server_task).await
                });
            } else {
                shared.trigger_full_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(2), server_task).await
                });
            }
            if shared.has_recorded_violation()
                || shared.finished.load(Ordering::SeqCst)
                || shared.has_any_continue_violation()
            {
                return finalize_outcome(&shared, &[], rt.handle(), started);
            }
            return CheckOutcome::ConfigError(err_msg);
        }
    };

    let finalize_sim_peers = |totals: ClusterTotals| {
        let mut slot = shared
            .final_totals
            .lock()
            .expect("final_totals lock poisoned");
        *slot = Some(totals);
        drop(slot);
        rt.block_on(async {
            let mut joins = tokio::task::JoinSet::new();
            for (peer_id, client_opt) in peer_clients.iter().enumerate() {
                if peer_id == shared.node_id {
                    continue;
                }
                let Some(client) = client_opt.clone() else {
                    continue;
                };
                let probe = QuiescenceProbe {
                    epoch: 0,
                    finalize: true,
                    total_distinct: totals.distinct_count,
                    total_generated: totals.generated_count,
                    max_depth: totals.max_depth,
                    total_checked: totals.checked_count,
                    total_queue_left: 0,
                    ..QuiescenceProbe::default()
                };
                joins.spawn(async move {
                    let mut backoff = Duration::from_millis(20);
                    for attempt in 0..5u8 {
                        let mut c = client.clone();
                        match tokio::time::timeout(
                            Duration::from_secs(2),
                            c.query_quiescence(probe.clone()),
                        )
                        .await
                        {
                            Ok(Ok(_)) => return,
                            Ok(Err(_)) | Err(_) => {
                                if attempt + 1 < 5 {
                                    tokio::time::sleep(backoff).await;
                                    backoff = (backoff * 2).min(Duration::from_millis(200));
                                }
                            }
                        }
                    }
                });
            }
            while joins.join_next().await.is_some() {}
        });
        shared.mark_finished();
        shared.trigger_full_shutdown();
    };

    if plan.node_id == 0 {
        if !check_assumes(eval, ctx, &shared, &peer_clients, rt.handle()) {
            shared.trigger_shutdown();
            let _ = rt.block_on(server_task);
            return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
        }
        let regs = ctx.tlc_registers_snapshot();
        shared.merge_collected_registers(&regs);
        if plan.resolved.is_assume_only {
            let stats = CheckStats {
                duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                ..CheckStats::default()
            };
            let totals = ClusterTotals {
                total_sent: 0,
                total_recv: 0,
                distinct_count: 0,
                generated_count: 0,
                max_depth: 0,
                checked_count: 0,
                queue_left: 0,
            };
            if let Some(v) = check_postcondition(eval, ctx, &plan.resolved, &stats) {
                rt.block_on(claim_and_broadcast_violation_with_totals_async(
                    &shared,
                    &peer_clients,
                    &v,
                    Some(totals),
                ));
            } else {
                finalize_sim_peers(totals);
            }
            let _ = rt.block_on(server_task);
            return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
        }
        if plan.nodes.len() > 1
            && !broadcast_tlc_registers(&shared, &peer_clients, rt.handle(), &regs)
        {
            shared.trigger_shutdown();
            let _ = rt.block_on(server_task);
            return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
        }
        shared.mark_init_ready();
    } else {
        if !shared.wait_for_init_ready_or_stop() {
            shared.trigger_shutdown();
            let _ = rt.block_on(server_task);
            return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
        }
        drain_and_restore_pending_registers(&shared, ctx);
    }

    let (total_traces, depth) = match plan.run_cfg.mode {
        RunMode::Simulate { traces, depth } => (traces, depth),
        RunMode::Check => (100, 100),
    };

    let spec = eval.spec();
    let hir = HirEvaluator::new(Arc::new(spec.clone()));
    let next_disjuncts = plan
        .resolved
        .next_expr
        .as_ref()
        .and_then(|e| hir.decompose_next_disjuncts(ctx, e));
    let fallback_disj_action = plan
        .resolved
        .next_expr
        .as_ref()
        .filter(|_| next_disjuncts.is_some())
        .and_then(|e| innermost_disj_wrapper_action(spec, ctx, e));

    let raw_inits = {
        let _print_suppress = (plan.node_id != 0).then(TlcPrintSuppressGuard::push);
        if plan.resolved.has_init {
            let _scope = TlcScopeGuard::push(TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: 0,
                queue: 0,
                rng_state: None,
            });
            match eval_init_plan(eval, ctx, &plan.init) {
                Ok(states) => states,
                Err(err) => {
                    if plan.node_id == 0 {
                        let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
                        claim_and_broadcast_violation(&shared, &peer_clients, rt.handle(), &v);
                    } else {
                        rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
                    }
                    shared.trigger_full_shutdown();
                    let _ = rt.block_on(async {
                        tokio::time::timeout(Duration::from_secs(2), server_task).await
                    });
                    return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
                }
            }
        } else {
            Vec::new()
        }
    };

    let raw_init_count = u64::try_from(raw_inits.len()).unwrap_or(u64::MAX);
    if raw_init_count == 0 {
        if plan.node_id == 0 {
            let v = Violation::EvalFailure {
                exit_code: 255,
                message: "There is no state satisfying the initial state predicate.".to_owned(),
                trace: Vec::new(),
            };
            claim_and_broadcast_violation(&shared, &peer_clients, rt.handle(), &v);
        } else {
            rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
        }
        shared.trigger_full_shutdown();
        let _ =
            rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });
        return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
    }

    let mut init_states = Vec::new();
    {
        let _print_suppress = (plan.node_id != 0).then(TlcPrintSuppressGuard::push);
        for s0 in raw_inits {
            let _inv_scope = TlcScopeGuard::push(TlcScopeState {
                level: 0,
                diameter: 1,
                distinct: i64::try_from(init_states.len().saturating_add(1)).unwrap_or(i64::MAX),
                queue: 0,
                rng_state: None,
            });
            let trace_init = vec![TraceState {
                action_label: INIT_LABEL.to_owned(),
                state: s0.clone(),
            }];
            let init_prov = SimInitTraceProvider { state: &s0 };
            let init_guard = TlcTraceGuard::push(&init_prov);
            if let Some(violation) =
                check_init_properties(eval, ctx, &plan.checks, &s0, &trace_init)
            {
                drop(init_guard);
                if plan.node_id == 0 {
                    let totals = ClusterTotals {
                        total_sent: 0,
                        total_recv: 0,
                        distinct_count: 1,
                        generated_count: 1,
                        max_depth: 0,
                        checked_count: 1,
                        queue_left: 0,
                    };
                    rt.block_on(claim_and_broadcast_violation_with_totals_async(
                        &shared,
                        &peer_clients,
                        &violation,
                        Some(totals),
                    ));
                } else {
                    rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
                }
                shared.trigger_full_shutdown();
                let _ = rt.block_on(async {
                    tokio::time::timeout(Duration::from_secs(2), server_task).await
                });
                return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
            }
            match eval_all_state_constraints(eval, ctx, &plan.resolved, &s0) {
                Ok(true) => {}
                Ok(false) => {
                    drop(init_guard);
                    continue;
                }
                Err(err) => {
                    drop(init_guard);
                    if plan.node_id == 0 {
                        let v = eval_error_to_violation(&err, 75, 75, true, trace_init);
                        claim_and_broadcast_violation(&shared, &peer_clients, rt.handle(), &v);
                    } else {
                        rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
                    }
                    shared.trigger_full_shutdown();
                    let _ = rt.block_on(async {
                        tokio::time::timeout(Duration::from_secs(2), server_task).await
                    });
                    return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
                }
            }
            drop(init_guard);
            init_states.push(s0);
        }
    }

    if !plan.resolved.is_assume_only && !plan.has_next {
        if plan.node_id == 0 {
            let v = Violation::EvalFailure {
                exit_code: 75,
                message: "No next state actions defined to generate successor states from."
                    .to_owned(),
                trace: Vec::new(),
            };
            let totals = ClusterTotals {
                total_sent: 0,
                total_recv: 0,
                distinct_count: raw_init_count,
                generated_count: raw_init_count,
                max_depth: 0,
                checked_count: raw_init_count,
                queue_left: 0,
            };
            rt.block_on(claim_and_broadcast_violation_with_totals_async(
                &shared,
                &peer_clients,
                &v,
                Some(totals),
            ));
        } else {
            rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
        }
        shared.trigger_full_shutdown();
        let _ =
            rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });
        return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
    }

    if init_states.is_empty() {
        if plan.node_id == 0 {
            let totals = ClusterTotals {
                total_sent: 0,
                total_recv: 0,
                distinct_count: raw_init_count,
                generated_count: raw_init_count,
                max_depth: 0,
                checked_count: raw_init_count,
                queue_left: 0,
            };
            let stats = CheckStats {
                states_generated: raw_init_count,
                distinct_states: raw_init_count,
                states_checked: raw_init_count,
                duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                ..CheckStats::default()
            };
            if let Some(v) = check_postcondition(eval, ctx, &plan.resolved, &stats) {
                rt.block_on(claim_and_broadcast_violation_with_totals_async(
                    &shared,
                    &peer_clients,
                    &v,
                    Some(totals),
                ));
            } else {
                finalize_sim_peers(totals);
            }
        } else {
            rt.block_on(wait_for_peer_shutdown_or_coord_lost(&shared, &peer_clients));
        }
        shared.trigger_full_shutdown();
        let _ =
            rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), server_task).await });
        return finalize_outcome(&shared, &peer_clients, rt.handle(), started);
    }

    let global_workers = plan.nodes.len() * plan.workers;
    let effective_seed = plan
        .run_cfg
        .seed
        .wrapping_add(plan.run_cfg.aril.cast_unsigned());
    let all_rngs = derive_worker_rngs(effective_seed, global_workers);
    let run_meta = current_tlc_run_meta();
    let local_completed_traces = AtomicU64::new(0);
    let local_action_counts: Mutex<HashMap<String, i64>> = Mutex::new(HashMap::new());
    let rt_handle = rt.handle();

    std::thread::scope(|scope| {
        for lw in 0..plan.workers {
            let global_wid = plan.node_id * plan.workers + lw;
            let local_traces = total_traces / global_workers
                + usize::from(global_wid < (total_traces % global_workers));
            let rng_init = all_rngs[global_wid].clone();
            let w_shared = Arc::clone(&shared);
            let w_clients = &peer_clients;
            let w_meta = run_meta.clone();
            let w_completed = &local_completed_traces;
            let w_actions = &local_action_counts;
            let w_inits = &init_states;
            let w_disj = &next_disjuncts;
            let w_fallback = &fallback_disj_action;
            let w_hir = &hir;

            std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                    let _meta_guard = w_meta.clone().map(TlcRunMetaGuard::push);
                    let _intern_guard = eistla_ir::InternTableGuard::ensure(ctx.intern());
                    let _reg_guard = TlcWorkerRegGuard::enter(HashMap::new());
                    let mut rng = rng_init;
                    let mut local_checked: u64 = 0;

                    for trace_idx in 0..local_traces {
                        if w_shared.is_stopped() || ctx.tlc_exit_requested() {
                            break;
                        }
                        let init_idx = rng.pick_index(w_inits.len());
                        let mut cur_state = w_inits[init_idx].clone();
                        local_checked += 1;
                        w_shared.checked_count.fetch_add(1, Ordering::Relaxed);

                        let mut trace = vec![TraceState {
                            action_label: INIT_LABEL.to_owned(),
                            state: cur_state.clone(),
                        }];
                        let mut action_counts: HashMap<String, i64> = HashMap::new();

                        for step in 0..depth {
                            if w_shared.is_stopped() || ctx.tlc_exit_requested() {
                                break;
                            }
                            let lvl = i64::try_from(step + 1).unwrap_or(i64::MAX);
                            let cur_diam = i64::try_from(
                                u64::from(w_shared.max_depth.load(Ordering::Relaxed))
                                    .max(u64::try_from(step + 1).unwrap_or(u64::MAX)),
                            )
                            .unwrap_or(i64::MAX);
                            let _step_scope = TlcScopeGuard::push(TlcScopeState {
                                level: lvl,
                                diameter: cur_diam,
                                distinct: i64::try_from(local_checked).unwrap_or(i64::MAX),
                                queue: 0,
                                rng_state: Some(rng.next_u64()),
                            });
                            let cur_act_name = trace
                                .last()
                                .and_then(|ts| ts.action_label.split(" line ").next())
                                .unwrap_or("")
                                .to_owned();
                            let incoming_action = TlcActionInfo {
                                name: cur_act_name,
                                span: None,
                                context: None,
                            };
                            let before_pick = local_checked;
                            let pick_res = {
                                let sim_trace_prov = SimTraceProvider {
                                    trace: &trace,
                                    extra_child: None,
                                    incoming: Some(incoming_action.clone()),
                                    outgoing: None,
                                    actions: &action_counts,
                                };
                                let _sim_trace = TlcTraceGuard::push(&sim_trace_prov);
                                pick_random_next_states(
                                    eval,
                                    w_hir,
                                    ctx,
                                    &plan.resolved,
                                    &plan.checks,
                                    &spec.module_names,
                                    w_disj.as_deref(),
                                    w_fallback.as_ref(),
                                    &cur_state,
                                    &trace,
                                    Some(&incoming_action),
                                    &action_counts,
                                    &mut rng,
                                    &mut local_checked,
                                )
                            };
                            let delta = local_checked.saturating_sub(before_pick);
                            if delta > 0 {
                                w_shared.checked_count.fetch_add(delta, Ordering::Relaxed);
                            }

                            let (mut transitions, any_raw_transition) = match pick_res {
                                Ok(ts) => ts,
                                Err(v) => {
                                    claim_and_broadcast_violation(
                                        &w_shared, w_clients, rt_handle, &v,
                                    );
                                    break;
                                }
                            };

                            if transitions.is_empty() {
                                if plan.check_deadlock
                                    && !any_raw_transition
                                    && !ctx.tlc_exit_requested()
                                    && !w_shared.is_stopped()
                                {
                                    match is_terminal_state(
                                        eval,
                                        ctx,
                                        plan.resolved.terminal,
                                        &cur_state,
                                    ) {
                                        Ok(true) => {}
                                        Ok(false) => {
                                            let v = Violation::Deadlock {
                                                trace: trace.clone(),
                                            };
                                            claim_and_broadcast_violation(
                                                &w_shared, w_clients, rt_handle, &v,
                                            );
                                        }
                                        Err(err) => {
                                            let v = eval_error_to_violation(
                                                &err,
                                                75,
                                                75,
                                                false,
                                                trace.clone(),
                                            );
                                            claim_and_broadcast_violation(
                                                &w_shared, w_clients, rt_handle, &v,
                                            );
                                        }
                                    }
                                }
                                break;
                            }

                            let pick_idx = rng.pick_index(transitions.len());
                            let chosen = transitions.swap_remove(pick_idx);
                            if let Some(ref act_name) = chosen.action_name {
                                *action_counts.entry(act_name.clone()).or_insert(0) += 1;
                            }
                            let action_label = format_action_label(
                                chosen.action_name.as_deref(),
                                chosen.span,
                                &spec.module_names,
                            );
                            let next_state = chosen.state;
                            trace.push(TraceState {
                                action_label,
                                state: next_state.clone(),
                            });
                            cur_state = next_state;
                            let cur_d = u32::try_from(step + 1).unwrap_or(u32::MAX);
                            w_shared.max_depth.fetch_max(cur_d, Ordering::Relaxed);
                        }

                        w_completed.fetch_add(1, Ordering::Relaxed);
                        if let Some(ref meta) = w_meta {
                            meta.completed_traces.fetch_add(1, Ordering::Relaxed);
                            meta.record_actions(&action_counts);
                        }
                        {
                            let mut map = w_actions.lock().expect("local_action_counts poisoned");
                            for (k, v) in &action_counts {
                                *map.entry(k.clone()).or_insert(0) += *v;
                            }
                        }

                        if let Some(ref prefix) = plan.run_cfg.simulate_file
                            && !w_shared.is_stopped()
                            && let Err(err_msg) = write_simulate_trace_file(
                                prefix,
                                &plan.run_cfg,
                                global_wid,
                                trace_idx,
                                &trace,
                                spec,
                                ctx,
                            )
                        {
                            w_shared.set_fatal_error(err_msg);
                            break;
                        }

                        if !w_shared.is_stopped() && !plan.checks.liveness_exprs.is_empty() {
                            match check_trace_liveness_exprs_with_assumptions(
                                eval,
                                ctx,
                                &plan.resolved.fairness,
                                &plan.resolved.quantified_fairness,
                                &plan.resolved.temporal_assumptions,
                                &plan.checks.liveness_exprs,
                                &trace,
                            ) {
                                Ok(Some(violation)) => {
                                    claim_and_broadcast_violation(
                                        &w_shared, w_clients, rt_handle, &violation,
                                    );
                                    break;
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    let v = eval_error_to_violation(&err, 77, 77, false, trace);
                                    claim_and_broadcast_violation(
                                        &w_shared, w_clients, rt_handle, &v,
                                    );
                                    break;
                                }
                            }
                        }
                    }

                    let dirty = tlc_worker_regs_drain();
                    if !dirty.is_empty() {
                        let updates: Vec<(i64, Value)> = dirty.into_iter().collect();
                        w_shared.merge_collected_registers(&updates);
                        ctx.tlc_registers_restore(&updates);
                    }
                })
                .expect("failed to spawn cluster simulate worker");
        }
    });

    if !shared.is_stopped() {
        let local_checked = shared.checked_count.load(Ordering::SeqCst);
        shared
            .generated_count
            .store(local_checked, Ordering::SeqCst);
        shared.distinct_count.store(local_checked, Ordering::SeqCst);
        let local_max_depth = shared.max_depth.load(Ordering::SeqCst);
        let local_traces_done = local_completed_traces.load(Ordering::SeqCst);
        let local_acts = local_action_counts
            .into_inner()
            .expect("local_action_counts poisoned");

        if plan.node_id == 0 {
            let expected_peers = plan.nodes.len().saturating_sub(1);
            rt.block_on(async {
                loop {
                    if shared.is_stopped() {
                        break;
                    }
                    let count = shared
                        .sim_summaries
                        .lock()
                        .expect("sim_summaries lock poisoned")
                        .len();
                    if count >= expected_peers {
                        break;
                    }
                    let notified = shared.sim_notify.notified();
                    tokio::select! {
                        () = notified => {}
                        () = tokio::time::sleep(Duration::from_millis(50)) => {}
                    }
                }
            });

            if !shared.is_stopped() {
                let summaries = shared
                    .sim_summaries
                    .lock()
                    .expect("sim_summaries lock poisoned")
                    .clone();
                let cctx = shared.codec_ctx();
                let mut total_checked = local_checked;
                let mut max_depth = local_max_depth;
                let mut total_traces_done = local_traces_done;
                let mut merged_acts = local_acts;
                let mut merged_regs: HashMap<i64, Value> = {
                    let g = shared
                        .collected_registers
                        .lock()
                        .expect("collected_registers lock poisoned");
                    g.clone()
                };
                for (reg, val) in ctx.tlc_registers_snapshot() {
                    merged_regs.entry(reg).or_insert(val);
                }

                let mut summary_err: Option<String> = None;
                for peer_id in 1..plan.nodes.len() {
                    let Some(s) = summaries.get(&u32::try_from(peer_id).unwrap_or(u32::MAX)) else {
                        continue;
                    };
                    if !s.fatal_error.is_empty() {
                        summary_err = Some(s.fatal_error.clone());
                        break;
                    }
                    total_checked = total_checked.saturating_add(s.states_checked);
                    max_depth = max_depth.max(s.max_depth);
                    total_traces_done = total_traces_done.saturating_add(s.completed_traces);
                    for a in &s.action_counts {
                        *merged_acts.entry(a.name.clone()).or_insert(0) += a.count;
                    }
                    for r in &s.registers {
                        match decode_value_with_ctx(&r.encoded_value, &cctx) {
                            Ok(val) => {
                                merged_regs.insert(r.reg, val);
                            }
                            Err(e) => {
                                summary_err = Some(format!(
                                    "Failed to decode register {} from peer {peer_id}: {e}",
                                    r.reg
                                ));
                                break;
                            }
                        }
                    }
                    if summary_err.is_some() {
                        break;
                    }
                }

                if let Some(msg) = summary_err {
                    shared.set_fatal_error(msg);
                } else {
                    if !merged_regs.is_empty() {
                        let regs_vec: Vec<(i64, Value)> = merged_regs.into_iter().collect();
                        shared.merge_collected_registers(&regs_vec);
                        ctx.tlc_registers_restore(&regs_vec);
                    }
                    if let Some(meta) = current_tlc_run_meta() {
                        meta.states_generated
                            .store(total_checked, Ordering::Relaxed);
                        meta.completed_traces.store(
                            i64::try_from(total_traces_done).unwrap_or(i64::MAX),
                            Ordering::Relaxed,
                        );
                        meta.record_actions(&merged_acts);
                    }
                    let totals = ClusterTotals {
                        total_sent: 0,
                        total_recv: 0,
                        distinct_count: total_checked,
                        generated_count: total_checked,
                        max_depth,
                        checked_count: total_checked,
                        queue_left: 0,
                    };
                    let total_stats = CheckStats {
                        states_generated: total_checked,
                        distinct_states: total_checked,
                        queue_left: 0,
                        max_depth: usize::try_from(max_depth).unwrap_or(usize::MAX),
                        states_checked: total_checked,
                        duration_ms: u64::try_from(started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                        ..CheckStats::default()
                    };
                    if let Some(v) = check_postcondition(eval, ctx, &plan.resolved, &total_stats) {
                        rt.block_on(claim_and_broadcast_violation_with_totals_async(
                            &shared,
                            &peer_clients,
                            &v,
                            Some(totals),
                        ));
                    } else {
                        finalize_sim_peers(totals);
                    }
                }
            }
        } else {
            let cctx = shared.codec_ctx();
            let mut reg_entries = Vec::new();
            let mut encode_err: Option<String> = None;
            {
                let regs_map = shared
                    .collected_registers
                    .lock()
                    .expect("collected_registers lock poisoned");
                for (&reg, val) in &*regs_map {
                    match encode_value_with_ctx(val, &cctx) {
                        Ok(encoded_value) => reg_entries.push(RegisterEntry { reg, encoded_value }),
                        Err(e) => {
                            encode_err = Some(e.message());
                            break;
                        }
                    }
                }
            }
            let act_entries = local_acts
                .into_iter()
                .map(|(name, count)| ActionCountEntry { name, count })
                .collect();
            let summary = SimSummary {
                node_id: u32::try_from(plan.node_id).unwrap_or(u32::MAX),
                states_checked: local_checked,
                max_depth: local_max_depth,
                completed_traces: local_traces_done,
                registers: reg_entries,
                action_counts: act_entries,
                fatal_error: encode_err.unwrap_or_default(),
            };
            if let Some(mut coord) = peer_clients.first().and_then(Clone::clone) {
                let send_res = rt.block_on(async move {
                    coord
                        .report_sim_summary(summary)
                        .await
                        .map_err(|e| format!("ReportSimSummary RPC to node 0 failed: {e}"))
                });
                if let Err(msg) = send_res {
                    shared.set_fatal_error(msg);
                } else {
                    let mut shutdown_rx = shared.subscribe_shutdown();
                    rt.block_on(async {
                        loop {
                            if shared.is_stopped() {
                                break;
                            }
                            tokio::select! {
                                () = wait_for_shutdown(&mut shutdown_rx) => break,
                                () = tokio::time::sleep(Duration::from_millis(20)) => {}
                            }
                        }
                    });
                }
            } else {
                shared.set_fatal_error("Missing client for coordinator node 0".to_owned());
            }
        }
    }

    maybe_broadcast_fatal_error(plan.node_id, &shared, &peer_clients, rt.handle());
    shared.trigger_shutdown();
    let _ = rt.block_on(server_task);
    finalize_outcome(&shared, &peer_clients, rt.handle(), started)
}

fn state_has_dynamic_text(state: &State, static_str_count: u16, static_atom_count: u16) -> bool {
    state
        .0
        .iter()
        .any(|v| value_has_dynamic_text(v, static_str_count, static_atom_count))
}

fn value_has_dynamic_text(val: &Value, static_str_count: u16, static_atom_count: u16) -> bool {
    match val {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Real(_, _)
        | Value::Infinity(_)
        | Value::IntRange(_, _) => false,
        Value::Str(s) => s.0 >= static_str_count,
        Value::Atom(a) => a.0 >= static_atom_count,
        Value::AtomSet(mask) => {
            *mask != 0 && static_atom_count < 64 && (*mask >> u32::from(static_atom_count)) != 0
        }
        Value::Set(items) | Value::Seq(items) => items
            .iter()
            .any(|v| value_has_dynamic_text(v, static_str_count, static_atom_count)),
        Value::Record(fields) => fields.iter().any(|(k, v)| {
            k.0 >= static_str_count
                || value_has_dynamic_text(v, static_str_count, static_atom_count)
        }),
        Value::AtomFunc(entries) => entries.iter().any(|(k, v)| {
            k.0 >= static_atom_count
                || value_has_dynamic_text(v, static_str_count, static_atom_count)
        }),
        Value::Func(entries) => entries.iter().any(|(k, v)| {
            value_has_dynamic_text(k, static_str_count, static_atom_count)
                || value_has_dynamic_text(v, static_str_count, static_atom_count)
        }),
        Value::LazySet(lazy) => lazy_has_dynamic_text(lazy, static_str_count, static_atom_count),
        Value::LazyFunc(_) => true,
    }
}

fn lazy_has_dynamic_text(lazy: &LazySet, static_str_count: u16, static_atom_count: u16) -> bool {
    match lazy {
        LazySet::Builtin(_) | LazySet::Seq(_) => false,
        LazySet::FuncSet { domain, codomain } => {
            value_has_dynamic_text(domain, static_str_count, static_atom_count)
                || value_has_dynamic_text(codomain, static_str_count, static_atom_count)
        }
        LazySet::RecordSet(fields) => fields.iter().any(|(k, v)| {
            k.0 >= static_str_count
                || value_has_dynamic_text(v, static_str_count, static_atom_count)
        }),
        LazySet::Subset(s) => value_has_dynamic_text(s, static_str_count, static_atom_count),
        LazySet::Union(parts)
        | LazySet::Intersect(parts)
        | LazySet::Cross(parts)
        | LazySet::Unnorm { items: parts, .. } => parts
            .iter()
            .any(|v| value_has_dynamic_text(v, static_str_count, static_atom_count)),
        LazySet::Diff(lhs, rhs) => {
            value_has_dynamic_text(lhs, static_str_count, static_atom_count)
                || value_has_dynamic_text(rhs, static_str_count, static_atom_count)
        }
        LazySet::SetPred { base, pred } => {
            if value_has_dynamic_text(base, static_str_count, static_atom_count) {
                return true;
            }
            let mut atoms = Vec::new();
            pred.collect_atoms(&mut atoms);
            atoms.iter().any(|a| a.0 >= static_atom_count)
        }
    }
}

fn value_has_lazy_set(val: &Value) -> bool {
    match val {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Real(_, _)
        | Value::Infinity(_)
        | Value::Str(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => false,
        Value::LazySet(_) | Value::LazyFunc(_) => true,
        Value::Set(items) | Value::Seq(items) => items.iter().any(value_has_lazy_set),
        Value::Record(fields) => fields.iter().any(|(_, v)| value_has_lazy_set(v)),
        Value::AtomFunc(entries) => entries.iter().any(|(_, v)| value_has_lazy_set(v)),
        Value::Func(entries) => entries
            .iter()
            .any(|(k, v)| value_has_lazy_set(k) || value_has_lazy_set(v)),
    }
}

fn canonicalize_value_lazy_sets(val: &Value) -> eistla_ir::EvalResult<Value> {
    if !value_has_lazy_set(val) {
        return Ok(val.clone());
    }
    match val {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Real(_, _)
        | Value::Infinity(_)
        | Value::Str(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => Ok(val.clone()),
        Value::LazySet(_) => {
            if !val.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canonical) = val.to_canonical()
            {
                canonicalize_value_lazy_sets(&canonical)
            } else if val.allows_empty_cross_enum(Span::default()) {
                Ok(val.clone())
            } else {
                let canonical = val.to_canonical()?;
                canonicalize_value_lazy_sets(&canonical)
            }
        }
        Value::LazyFunc(lf) => {
            if let Some(canonical) = val.lazy_func_as_canonical_for_cmp() {
                canonicalize_value_lazy_sets(&canonical)
            } else if !lf
                .eval
                .domain()
                .exceeds_enum_limit(Span::default())
                .unwrap_or(true)
                && let Ok(canonical) = val.to_canonical_func(Span::default())
            {
                canonicalize_value_lazy_sets(&canonical)
            } else if lf.eval.domain().allows_empty_cross_enum(Span::default())
                && lf.to_wire_repr().is_some()
            {
                Ok(val.clone())
            } else {
                let canonical = val.to_canonical_func(Span::default())?;
                canonicalize_value_lazy_sets(&canonical)
            }
        }
        Value::Set(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(canonicalize_value_lazy_sets(item)?);
            }
            Value::make_set(out, Span::default())
        }
        Value::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(canonicalize_value_lazy_sets(item)?);
            }
            Ok(Value::Seq(Arc::from(out)))
        }
        Value::Record(fields) => {
            let mut out = Vec::with_capacity(fields.len());
            for (k, v) in fields.iter() {
                out.push((*k, canonicalize_value_lazy_sets(v)?));
            }
            Ok(Value::Record(Arc::from(out)))
        }
        Value::AtomFunc(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries.iter() {
                out.push((*k, canonicalize_value_lazy_sets(v)?));
            }
            Ok(Value::AtomFunc(Arc::from(out)))
        }
        Value::Func(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries.iter() {
                out.push((
                    canonicalize_value_lazy_sets(k)?,
                    canonicalize_value_lazy_sets(v)?,
                ));
            }
            Value::make_func(out, Span::default())
        }
    }
}

pub(crate) fn canonicalize_state_lazy_sets(state: &State) -> eistla_ir::EvalResult<Cow<'_, State>> {
    if !state.0.iter().any(value_has_lazy_set) {
        return Ok(Cow::Borrowed(state));
    }
    let mut out = Vec::with_capacity(state.0.len());
    for v in &state.0 {
        out.push(canonicalize_value_lazy_sets(v)?);
    }
    Ok(Cow::Owned(State(out.into_boxed_slice())))
}

pub(crate) fn cluster_canonical_fp128(
    ctx: &dyn EvalContext,
    state: &State,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<u128> {
    let state = canonicalize_state_lazy_sets(state)?;
    if !state_has_dynamic_text(&state, static_str_count, static_atom_count) {
        return ctx.canonical_fp128(&state);
    }
    let intern = ctx.intern();
    let mut best: Vec<Value> = state.0.to_vec();
    for perm in ctx.symmetry_perms() {
        let permuted: Vec<Value> = state.0.iter().map(|v| v.permute(perm)).collect();
        if cmp_value_slice_by_text(
            &permuted,
            &best,
            intern,
            static_str_count,
            static_atom_count,
        ) == std::cmp::Ordering::Less
        {
            best = permuted;
        }
    }
    fingerprint_state_by_str_text(&best, intern, static_str_count, static_atom_count)
}

fn cmp_str_by_text(
    a: StrId,
    b: StrId,
    intern: &InternTable,
    static_str_count: u16,
) -> std::cmp::Ordering {
    let a_dyn = a.0 >= static_str_count;
    let b_dyn = b.0 >= static_str_count;
    match (a_dyn, b_dyn) {
        (false, false) => a.cmp(&b),
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
        (true, true) => intern.get_str_utf16(a).cmp(&intern.get_str_utf16(b)),
    }
}

fn cmp_atom_by_text(
    a: AtomId,
    b: AtomId,
    intern: &InternTable,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    let a_dyn = a.0 >= static_atom_count;
    let b_dyn = b.0 >= static_atom_count;
    match (a_dyn, b_dyn) {
        (false, false) => a.cmp(&b),
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
        (true, true) => intern.get_atom(a).cmp(&intern.get_atom(b)),
    }
}

fn cmp_atom_perm_by_text(
    pa: &[(AtomId, AtomId)],
    pb: &[(AtomId, AtomId)],
    intern: &InternTable,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    let mut sa: Vec<(AtomId, AtomId)> = pa.to_vec();
    let mut sb: Vec<(AtomId, AtomId)> = pb.to_vec();
    let cmp_pair = |x: &(AtomId, AtomId), y: &(AtomId, AtomId)| {
        cmp_atom_by_text(x.0, y.0, intern, static_atom_count)
            .then_with(|| cmp_atom_by_text(x.1, y.1, intern, static_atom_count))
    };
    sa.sort_by(cmp_pair);
    sb.sort_by(cmp_pair);
    for (x, y) in sa.iter().zip(sb.iter()) {
        let ord = cmp_pair(x, y);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    sa.len().cmp(&sb.len())
}

fn feed_atom_perm_by_str_text(
    perm: &[(AtomId, AtomId)],
    h: &mut LocalSip128,
    intern: &InternTable,
    static_atom_count: u16,
) {
    let mut sorted: Vec<(AtomId, AtomId)> = perm.to_vec();
    sorted.sort_by(|x, y| {
        cmp_atom_by_text(x.0, y.0, intern, static_atom_count)
            .then_with(|| cmp_atom_by_text(x.1, y.1, intern, static_atom_count))
    });
    let plen = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
    h.write_bytes(&plen.to_le_bytes());
    for (orig, mapped) in sorted {
        feed_atom_id(h, orig, intern, static_atom_count);
        feed_atom_id(h, mapped, intern, static_atom_count);
    }
}

fn atom_set_sorted_elems(mask: u64, intern: &InternTable, static_atom_count: u16) -> Vec<AtomId> {
    let mut out = Vec::with_capacity(mask.count_ones() as usize);
    let mut m = mask;
    while m != 0 {
        let bit = m.trailing_zeros();
        m &= m - 1;
        out.push(AtomId(u16::try_from(bit).unwrap_or(u16::MAX)));
    }
    out.sort_by(|a, b| cmp_atom_by_text(*a, *b, intern, static_atom_count));
    out
}

const fn is_dyn_atom_set(mask: u64, static_atom_count: u16) -> bool {
    mask != 0 && static_atom_count < 64 && (mask >> (static_atom_count as u32)) != 0
}

fn value_rank_for_text(v: &Value, static_atom_count: u16) -> u8 {
    match v {
        Value::Bool(_) => 0,
        Value::Int(_) => 1,
        Value::Real(_, _) => 13,
        Value::Infinity(_) => 14,
        Value::Str(_) => 2,
        Value::Atom(_) => 3,
        Value::AtomSet(mask) => {
            if is_dyn_atom_set(*mask, static_atom_count) {
                6
            } else {
                4
            }
        }
        Value::IntRange(_, _) => 5,
        Value::Set(_) => 6,
        Value::Seq(_) => 7,
        Value::Record(_) => 8,
        Value::AtomFunc(_) => 9,
        Value::Func(_) => 10,
        Value::LazySet(_) => 11,
        Value::LazyFunc(_) => 12,
    }
}

fn cmp_value_slice_by_text(
    a: &[Value],
    b: &[Value],
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

#[allow(clippy::too_many_lines)]
fn cmp_lazy_set_by_str_text(
    a: &LazySet,
    b: &LazySet,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    let rank = |l: &LazySet| -> u8 {
        match l {
            LazySet::Builtin(_) => 0,
            LazySet::FuncSet { .. } => 1,
            LazySet::RecordSet(_) => 2,
            LazySet::Subset(_) => 3,
            LazySet::Seq(_) => 4,
            LazySet::Union(_) => 5,
            LazySet::Intersect(_) => 6,
            LazySet::Diff(_, _) => 7,
            LazySet::Cross(_) => 8,
            LazySet::SetPred { .. } => 9,
            LazySet::Unnorm { .. } => 10,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (LazySet::Builtin(x), LazySet::Builtin(y)) => x.cmp(y),
        (
            LazySet::FuncSet {
                domain: da,
                codomain: ca,
            },
            LazySet::FuncSet {
                domain: db,
                codomain: cb,
            },
        ) => cmp_value_by_str_text(da, db, intern, static_str_count, static_atom_count).then_with(
            || cmp_value_by_str_text(ca, cb, intern, static_str_count, static_atom_count),
        ),
        (LazySet::RecordSet(fa), LazySet::RecordSet(fb)) => {
            let mut sa: Vec<(StrId, &Value)> = fa.iter().map(|(k, v)| (*k, v)).collect();
            let mut sb: Vec<(StrId, &Value)> = fb.iter().map(|(k, v)| (*k, v)).collect();
            sa.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            sb.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            for ((kx, vx), (ky, vy)) in sa.iter().zip(sb.iter()) {
                let o = cmp_str_by_text(*kx, *ky, intern, static_str_count).then_with(|| {
                    cmp_value_by_str_text(vx, vy, intern, static_str_count, static_atom_count)
                });
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (LazySet::Subset(x), LazySet::Subset(y)) | (LazySet::Seq(x), LazySet::Seq(y)) => {
            cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count)
        }
        (LazySet::Union(pa), LazySet::Union(pb))
        | (LazySet::Intersect(pa), LazySet::Intersect(pb))
        | (LazySet::Cross(pa), LazySet::Cross(pb))
        | (LazySet::Unnorm { items: pa, .. }, LazySet::Unnorm { items: pb, .. }) => {
            cmp_value_slice_by_text(pa, pb, intern, static_str_count, static_atom_count)
        }
        (LazySet::Diff(la, ra), LazySet::Diff(lb, rb)) => {
            cmp_value_by_str_text(la, lb, intern, static_str_count, static_atom_count).then_with(
                || cmp_value_by_str_text(ra, rb, intern, static_str_count, static_atom_count),
            )
        }
        (LazySet::SetPred { base: ba, pred: pa }, LazySet::SetPred { base: bb, pred: pb }) => {
            let bo = cmp_value_by_str_text(ba, bb, intern, static_str_count, static_atom_count);
            if bo != std::cmp::Ordering::Equal {
                return bo;
            }
            if pa.identity_tag() == pb.identity_tag() {
                return std::cmp::Ordering::Equal;
            }
            match (pa.to_wire_repr(), pb.to_wire_repr()) {
                (Some(ra), Some(rb)) => {
                    let ra = alpha_normalize_set_pred_wire_repr(&ra);
                    let rb = alpha_normalize_set_pred_wire_repr(&rb);
                    ra.in_prime
                        .cmp(&rb.in_prime)
                        .then_with(|| ra.solver_let_seqs.cmp(&rb.solver_let_seqs))
                        .then_with(|| {
                            ra.pattern
                                .to_semantic_bytes()
                                .cmp(&rb.pattern.to_semantic_bytes())
                        })
                        .then_with(|| {
                            ra.pred
                                .to_semantic_bytes()
                                .cmp(&rb.pred.to_semantic_bytes())
                        })
                        .then_with(|| {
                            cmp_wire_view_by_str_text(
                                &ra.view,
                                &rb.view,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )
                        })
                        .then_with(|| {
                            cmp_wire_bindings_by_str_text(
                                &ra.captured_locals,
                                &rb.captured_locals,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )
                        })
                        .then_with(|| {
                            cmp_atom_perm_by_text(
                                &ra.atom_perm,
                                &rb.atom_perm,
                                intern,
                                static_atom_count,
                            )
                        })
                }
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => pa.identity_tag().cmp(&pb.identity_tag()),
            }
        }
        _ => std::cmp::Ordering::Equal,
    }
}

#[allow(clippy::too_many_lines)]
fn cmp_value_by_str_text(
    a: &Value,
    b: &Value,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    if matches!(a, Value::LazySet(_))
        && a.allows_empty_cross_enum(Span::default())
        && !a.exceeds_enum_limit(Span::default()).unwrap_or(true)
        && let Ok(ca) = a.to_canonical()
    {
        return cmp_value_by_str_text(&ca, b, intern, static_str_count, static_atom_count);
    }
    if matches!(b, Value::LazySet(_))
        && b.allows_empty_cross_enum(Span::default())
        && !b.exceeds_enum_limit(Span::default()).unwrap_or(true)
        && let Ok(cb) = b.to_canonical()
    {
        return cmp_value_by_str_text(a, &cb, intern, static_str_count, static_atom_count);
    }
    let ra = value_rank_for_text(a, static_atom_count);
    let rb = value_rank_for_text(b, static_atom_count);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Int(x), Value::Int(y)) => x.cmp(y),
        (Value::Real(an, ad), Value::Real(bn, bd)) => {
            (i128::from(*an) * i128::from(*bd)).cmp(&(i128::from(*bn) * i128::from(*ad)))
        }
        (Value::Infinity(a_neg), Value::Infinity(b_neg)) => b_neg.cmp(a_neg),
        (Value::Str(x), Value::Str(y)) => cmp_str_by_text(*x, *y, intern, static_str_count),
        (Value::Atom(x), Value::Atom(y)) => cmp_atom_by_text(*x, *y, intern, static_atom_count),
        (Value::AtomSet(x), Value::AtomSet(y)) => {
            if !is_dyn_atom_set(*x, static_atom_count) && !is_dyn_atom_set(*y, static_atom_count) {
                x.cmp(y)
            } else {
                let sa = atom_set_sorted_elems(*x, intern, static_atom_count);
                let sb = atom_set_sorted_elems(*y, intern, static_atom_count);
                for (ax, ay) in sa.iter().zip(sb.iter()) {
                    let ord = cmp_atom_by_text(*ax, *ay, intern, static_atom_count);
                    if ord != std::cmp::Ordering::Equal {
                        return ord;
                    }
                }
                sa.len().cmp(&sb.len())
            }
        }
        (Value::AtomSet(mask), Value::Set(ys)) => {
            let sa: Vec<Value> = atom_set_sorted_elems(*mask, intern, static_atom_count)
                .into_iter()
                .map(Value::Atom)
                .collect();
            let mut sb: Vec<&Value> = ys.iter().collect();
            sb.sort_by(|x, y| {
                cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count)
            });
            for (x, y) in sa.iter().zip(sb.iter()) {
                let ord = cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::Set(xs), Value::AtomSet(mask)) => {
            let mut sa: Vec<&Value> = xs.iter().collect();
            sa.sort_by(|x, y| {
                cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count)
            });
            let sb: Vec<Value> = atom_set_sorted_elems(*mask, intern, static_atom_count)
                .into_iter()
                .map(Value::Atom)
                .collect();
            for (x, y) in sa.iter().zip(sb.iter()) {
                let ord = cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::IntRange(x0, x1), Value::IntRange(y0, y1)) => x0.cmp(y0).then_with(|| x1.cmp(y1)),
        (Value::Set(xs), Value::Set(ys)) => {
            let mut sa: Vec<&Value> = xs.iter().collect();
            let mut sb: Vec<&Value> = ys.iter().collect();
            sa.sort_by(|x, y| {
                cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count)
            });
            sb.sort_by(|x, y| {
                cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count)
            });
            for (x, y) in sa.iter().zip(sb.iter()) {
                let ord = cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::Seq(xs), Value::Seq(ys)) => {
            cmp_value_slice_by_text(xs, ys, intern, static_str_count, static_atom_count)
        }
        (Value::Record(xs), Value::Record(ys)) => {
            let mut sa: Vec<(StrId, &Value)> = xs.iter().map(|(k, v)| (*k, v)).collect();
            let mut sb: Vec<(StrId, &Value)> = ys.iter().map(|(k, v)| (*k, v)).collect();
            sa.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            sb.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            for ((kx, vx), (ky, vy)) in sa.iter().zip(sb.iter()) {
                let ord = cmp_str_by_text(*kx, *ky, intern, static_str_count).then_with(|| {
                    cmp_value_by_str_text(vx, vy, intern, static_str_count, static_atom_count)
                });
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::AtomFunc(xs), Value::AtomFunc(ys)) => {
            let mut sa: Vec<(AtomId, &Value)> = xs.iter().map(|(k, v)| (*k, v)).collect();
            let mut sb: Vec<(AtomId, &Value)> = ys.iter().map(|(k, v)| (*k, v)).collect();
            sa.sort_by(|x, y| cmp_atom_by_text(x.0, y.0, intern, static_atom_count));
            sb.sort_by(|x, y| cmp_atom_by_text(x.0, y.0, intern, static_atom_count));
            for ((kx, vx), (ky, vy)) in sa.iter().zip(sb.iter()) {
                let ord = cmp_atom_by_text(*kx, *ky, intern, static_atom_count).then_with(|| {
                    cmp_value_by_str_text(vx, vy, intern, static_str_count, static_atom_count)
                });
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::Func(xs), Value::Func(ys)) => {
            let mut sa: Vec<(&Value, &Value)> = xs.iter().map(|(k, v)| (k, v)).collect();
            let mut sb: Vec<(&Value, &Value)> = ys.iter().map(|(k, v)| (k, v)).collect();
            sa.sort_by(|x, y| {
                cmp_value_by_str_text(x.0, y.0, intern, static_str_count, static_atom_count)
            });
            sb.sort_by(|x, y| {
                cmp_value_by_str_text(x.0, y.0, intern, static_str_count, static_atom_count)
            });
            for ((kx, vx), (ky, vy)) in sa.iter().zip(sb.iter()) {
                let ord =
                    cmp_value_by_str_text(kx, ky, intern, static_str_count, static_atom_count)
                        .then_with(|| {
                            cmp_value_by_str_text(
                                vx,
                                vy,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )
                        });
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::LazySet(x), Value::LazySet(y)) => {
            cmp_lazy_set_by_str_text(x, y, intern, static_str_count, static_atom_count)
        }
        (Value::LazyFunc(_), Value::LazyFunc(_)) => {
            match (
                canonicalize_value_lazy_sets(a),
                canonicalize_value_lazy_sets(b),
            ) {
                (Ok(ca), Ok(cb))
                    if !(matches!(ca, Value::LazyFunc(_)) && matches!(cb, Value::LazyFunc(_))) =>
                {
                    cmp_value_by_str_text(&ca, &cb, intern, static_str_count, static_atom_count)
                }
                (Ok(ca), Ok(cb)) => {
                    cmp_lazy_func_by_str_text(&ca, &cb, intern, static_str_count, static_atom_count)
                }
                _ => cmp_lazy_func_by_str_text(a, b, intern, static_str_count, static_atom_count),
            }
        }
        _ => std::cmp::Ordering::Equal,
    }
}

fn cmp_lazy_func_by_str_text(
    a: &Value,
    b: &Value,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    match (
        a.unenum_const_lazy_func_parts(),
        b.unenum_const_lazy_func_parts(),
    ) {
        (Some((da, va, mut ova)), Some((db, vb, mut ovb))) => {
            let ord = cmp_value_by_str_text(da, db, intern, static_str_count, static_atom_count)
                .then_with(|| {
                    cmp_value_by_str_text(&va, &vb, intern, static_str_count, static_atom_count)
                });
            if ord != std::cmp::Ordering::Equal {
                return ord;
            }
            ova.sort_by(|(ka, _), (kb, _)| {
                cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
            });
            ovb.sort_by(|(ka, _), (kb, _)| {
                cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
            });
            for ((ka, eva), (kb, evb)) in ova.iter().zip(ovb.iter()) {
                let ko = cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
                    .then_with(|| {
                        cmp_value_by_str_text(eva, evb, intern, static_str_count, static_atom_count)
                    });
                if ko != std::cmp::Ordering::Equal {
                    return ko;
                }
            }
            ova.len().cmp(&ovb.len())
        }
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => {
            let (Value::LazyFunc(la), Value::LazyFunc(lb)) = (a, b) else {
                return a.cmp(b);
            };
            match (la.to_wire_repr(), lb.to_wire_repr()) {
                (Some(mut ra), Some(mut rb)) => {
                    let eo = cmp_lazy_func_eval_wire_by_str_text(
                        &ra.eval,
                        &rb.eval,
                        intern,
                        static_str_count,
                        static_atom_count,
                    );
                    if eo != std::cmp::Ordering::Equal {
                        return eo;
                    }
                    ra.overrides.sort_by(|(ka, _), (kb, _)| {
                        cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
                    });
                    rb.overrides.sort_by(|(ka, _), (kb, _)| {
                        cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
                    });
                    for ((ka, va), (kb, vb)) in ra.overrides.iter().zip(rb.overrides.iter()) {
                        let o = cmp_value_by_str_text(
                            ka,
                            kb,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )
                        .then_with(|| {
                            cmp_value_by_str_text(
                                va,
                                vb,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )
                        });
                        if o != std::cmp::Ordering::Equal {
                            return o;
                        }
                    }
                    ra.overrides.len().cmp(&rb.overrides.len())
                }
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.cmp(b),
            }
        }
    }
}

fn cmp_wire_view_by_str_text(
    a: &SetPredWireView,
    b: &SetPredWireView,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    let cmp_opt_slice = |sa: &[Option<Value>], sb: &[Option<Value>]| -> std::cmp::Ordering {
        for (xa, xb) in sa.iter().zip(sb.iter()) {
            let o = match (xa, xb) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Less,
                (Some(_), None) => std::cmp::Ordering::Greater,
                (Some(va), Some(vb)) => {
                    cmp_value_by_str_text(va, vb, intern, static_str_count, static_atom_count)
                }
            };
            if o != std::cmp::Ordering::Equal {
                return o;
            }
        }
        sa.len().cmp(&sb.len())
    };
    match (a, b) {
        (
            SetPredWireView::Complete {
                cur: ca,
                next: na,
                enabled_next: ena,
                enabled_cur: eca,
            },
            SetPredWireView::Complete {
                cur: cb,
                next: nb,
                enabled_next: enb,
                enabled_cur: ecb,
            },
        ) => {
            let co = cmp_opt_slice(ca, cb);
            if co != std::cmp::Ordering::Equal {
                return co;
            }
            let no = match (na, nb) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Less,
                (Some(_), None) => std::cmp::Ordering::Greater,
                (Some(sa), Some(sb)) => cmp_opt_slice(sa, sb),
            };
            if no != std::cmp::Ordering::Equal {
                return no;
            }
            let eno = match (ena, enb) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Less,
                (Some(_), None) => std::cmp::Ordering::Greater,
                (Some((ia, sa)), Some((ib, sb))) => ia.cmp(ib).then_with(|| cmp_opt_slice(sa, sb)),
            };
            if eno != std::cmp::Ordering::Equal {
                return eno;
            }
            for ((ia, sa), (ib, sb)) in eca.iter().zip(ecb.iter()) {
                let o = ia.cmp(ib).then_with(|| {
                    cmp_value_slice_by_text(sa, sb, intern, static_str_count, static_atom_count)
                });
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
            eca.len().cmp(&ecb.len())
        }
        (SetPredWireView::Complete { .. }, SetPredWireView::PartialInit(_)) => {
            std::cmp::Ordering::Less
        }
        (SetPredWireView::PartialInit(_), SetPredWireView::Complete { .. }) => {
            std::cmp::Ordering::Greater
        }
        (SetPredWireView::PartialInit(sa), SetPredWireView::PartialInit(sb)) => {
            cmp_opt_slice(sa, sb)
        }
    }
}

fn cmp_wire_bindings_by_str_text(
    a: &[(LocalId, SetPredWireBinding)],
    b: &[(LocalId, SetPredWireBinding)],
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    for ((ia, ba), (ib, bb)) in a.iter().zip(b.iter()) {
        let o = ia.0.cmp(&ib.0).then_with(|| {
            cmp_wire_binding_by_str_text(ba, bb, intern, static_str_count, static_atom_count)
        });
        if o != std::cmp::Ordering::Equal {
            return o;
        }
    }
    a.len().cmp(&b.len())
}

#[allow(clippy::too_many_lines)]
fn cmp_wire_binding_by_str_text(
    a: &SetPredWireBinding,
    b: &SetPredWireBinding,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    let rank = |x: &SetPredWireBinding| -> u8 {
        match x {
            SetPredWireBinding::Val(_) => 0,
            SetPredWireBinding::Call(_) => 1,
            SetPredWireBinding::Lazy { .. } => 2,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (SetPredWireBinding::Val(va), SetPredWireBinding::Val(vb)) => {
            cmp_value_by_str_text(va, vb, intern, static_str_count, static_atom_count)
        }
        (SetPredWireBinding::Call(ca), SetPredWireBinding::Call(cb)) => {
            let crank = |c: &SetPredWireCallable| -> u8 {
                match c {
                    SetPredWireCallable::OpRef(_) => 0,
                    SetPredWireCallable::Lambda { .. } => 1,
                    SetPredWireCallable::LocalOp { .. } => 2,
                }
            };
            let rca = crank(ca);
            let rcb = crank(cb);
            if rca != rcb {
                return rca.cmp(&rcb);
            }
            match (ca, cb) {
                (SetPredWireCallable::OpRef(oa), SetPredWireCallable::OpRef(ob)) => oa.0.cmp(&ob.0),
                (
                    SetPredWireCallable::Lambda {
                        params: pa,
                        body: ba,
                        captured: caa,
                    },
                    SetPredWireCallable::Lambda {
                        params: pb,
                        body: bb,
                        captured: cab,
                    },
                ) => pa
                    .iter()
                    .map(|p| p.0)
                    .cmp(pb.iter().map(|p| p.0))
                    .then_with(|| ba.to_semantic_bytes().cmp(&bb.to_semantic_bytes()))
                    .then_with(|| {
                        cmp_wire_bindings_by_str_text(
                            caa,
                            cab,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )
                    }),
                (
                    SetPredWireCallable::LocalOp {
                        def: da,
                        siblings: sa,
                        captured: caa,
                    },
                    SetPredWireCallable::LocalOp {
                        def: db,
                        siblings: sb,
                        captured: cab,
                    },
                ) => da
                    .to_semantic_bytes()
                    .cmp(&db.to_semantic_bytes())
                    .then_with(|| sa.len().cmp(&sb.len()))
                    .then_with(|| {
                        for (x, y) in sa.iter().zip(sb.iter()) {
                            let o = x.to_semantic_bytes().cmp(&y.to_semantic_bytes());
                            if o != std::cmp::Ordering::Equal {
                                return o;
                            }
                        }
                        std::cmp::Ordering::Equal
                    })
                    .then_with(|| {
                        cmp_wire_bindings_by_str_text(
                            caa,
                            cab,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )
                    }),
                _ => std::cmp::Ordering::Equal,
            }
        }
        (
            SetPredWireBinding::Lazy {
                expr: ea,
                captured: ca,
                siblings: sa,
                in_prime: ipa,
                memoize: _,
                enabled_scope_id: esa,
                cached: _,
            },
            SetPredWireBinding::Lazy {
                expr: eb,
                captured: cb,
                siblings: sb,
                in_prime: ipb,
                memoize: _,
                enabled_scope_id: esb,
                cached: _,
            },
        ) => ipa
            .cmp(ipb)
            .then_with(|| esa.cmp(esb))
            .then_with(|| ea.to_semantic_bytes().cmp(&eb.to_semantic_bytes()))
            .then_with(|| sa.len().cmp(&sb.len()))
            .then_with(|| {
                for (x, y) in sa.iter().zip(sb.iter()) {
                    let o = x.to_semantic_bytes().cmp(&y.to_semantic_bytes());
                    if o != std::cmp::Ordering::Equal {
                        return o;
                    }
                }
                std::cmp::Ordering::Equal
            })
            .then_with(|| {
                cmp_wire_bindings_by_str_text(ca, cb, intern, static_str_count, static_atom_count)
            }),
        _ => std::cmp::Ordering::Equal,
    }
}

#[allow(clippy::too_many_lines)]
fn cmp_lazy_func_eval_wire_by_str_text(
    a: &LazyFuncEvalWireRepr,
    b: &LazyFuncEvalWireRepr,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> std::cmp::Ordering {
    let rank = |r: &LazyFuncEvalWireRepr| -> u8 {
        match r {
            LazyFuncEvalWireRepr::Const { .. } => 0,
            LazyFuncEvalWireRepr::Lambda { .. } => 1,
            LazyFuncEvalWireRepr::Runtime { .. } => 2,
        }
    };
    let ra = rank(a);
    let rb = rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    let a_norm;
    let b_norm;
    let (ea, eb) = match (a, b) {
        (LazyFuncEvalWireRepr::Runtime { .. }, LazyFuncEvalWireRepr::Runtime { .. }) => {
            a_norm = alpha_normalize_lazy_func_eval_wire_repr(a);
            b_norm = alpha_normalize_lazy_func_eval_wire_repr(b);
            (&a_norm, &b_norm)
        }
        _ => (a, b),
    };
    match (ea, eb) {
        (
            LazyFuncEvalWireRepr::Const {
                domain: da,
                val: va,
            },
            LazyFuncEvalWireRepr::Const {
                domain: db,
                val: vb,
            },
        ) => cmp_value_by_str_text(da, db, intern, static_str_count, static_atom_count).then_with(
            || cmp_value_by_str_text(va, vb, intern, static_str_count, static_atom_count),
        ),
        (
            LazyFuncEvalWireRepr::Lambda {
                domain: da,
                entries: ea,
            },
            LazyFuncEvalWireRepr::Lambda {
                domain: db,
                entries: eb,
            },
        ) => {
            let do_ = cmp_value_by_str_text(da, db, intern, static_str_count, static_atom_count);
            if do_ != std::cmp::Ordering::Equal {
                return do_;
            }
            let mut sea: Vec<&(Value, Value)> = ea.iter().collect();
            let mut seb: Vec<&(Value, Value)> = eb.iter().collect();
            sea.sort_by(|(ka, _), (kb, _)| {
                cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
            });
            seb.sort_by(|(ka, _), (kb, _)| {
                cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
            });
            for ((ka, va), (kb, vb)) in sea.into_iter().zip(seb) {
                let o = cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
                    .then_with(|| {
                        cmp_value_by_str_text(va, vb, intern, static_str_count, static_atom_count)
                    });
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
            ea.len().cmp(&eb.len())
        }
        (
            LazyFuncEvalWireRepr::Runtime {
                domain: da,
                self_local: sla,
                binders: bia,
                body: boa,
                view: va,
                in_prime: ipa,
                captured_locals: ca,
                solver_let_seqs: sqa,
                atom_perm: apa,
            },
            LazyFuncEvalWireRepr::Runtime {
                domain: db,
                self_local: slb,
                binders: bib,
                body: bob,
                view: vb,
                in_prime: ipb,
                captured_locals: cb,
                solver_let_seqs: sqb,
                atom_perm: apb,
            },
        ) => cmp_value_by_str_text(da, db, intern, static_str_count, static_atom_count)
            .then_with(|| sla.map(|x| x.0).cmp(&slb.map(|x| x.0)))
            .then_with(|| ipa.cmp(ipb))
            .then_with(|| sqa.cmp(sqb))
            .then_with(|| bia.len().cmp(&bib.len()))
            .then_with(|| {
                for (x, y) in bia.iter().zip(bib.iter()) {
                    let o = x
                        .pattern
                        .to_semantic_bytes()
                        .cmp(&y.pattern.to_semantic_bytes());
                    if o != std::cmp::Ordering::Equal {
                        return o;
                    }
                }
                std::cmp::Ordering::Equal
            })
            .then_with(|| boa.to_semantic_bytes().cmp(&bob.to_semantic_bytes()))
            .then_with(|| {
                cmp_wire_view_by_str_text(va, vb, intern, static_str_count, static_atom_count)
            })
            .then_with(|| {
                cmp_wire_bindings_by_str_text(ca, cb, intern, static_str_count, static_atom_count)
            })
            .then_with(|| cmp_atom_perm_by_text(apa, apb, intern, static_atom_count)),
        _ => std::cmp::Ordering::Equal,
    }
}

fn fingerprint_state_by_str_text(
    values: &[Value],
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<u128> {
    let mut h = LocalSip128::new();
    let count = u64::try_from(values.len()).unwrap_or(u64::MAX);
    h.write_bytes(&count.to_le_bytes());
    for v in values {
        feed_value_by_str_text(v, &mut h, intern, static_str_count, static_atom_count)?;
    }
    Ok(h.finish())
}

fn feed_str_id(h: &mut LocalSip128, s: StrId, intern: &InternTable, static_str_count: u16) {
    if s.0 >= static_str_count {
        if intern.has_unpaired_surrogate(s) {
            let units = intern.get_str_utf16(s);
            h.write_u8(0x23);
            let len = u64::try_from(units.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for u in units {
                h.write_bytes(&u.to_le_bytes());
            }
        } else {
            let text = intern.get_str(s);
            h.write_u8(0x13);
            let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            h.write_bytes(text.as_bytes());
        }
    } else {
        h.write_u8(0x03);
        h.write_bytes(&s.0.to_le_bytes());
    }
}

fn feed_atom_id(h: &mut LocalSip128, a: AtomId, intern: &InternTable, static_atom_count: u16) {
    if a.0 >= static_atom_count {
        let text = intern.get_atom(a);
        h.write_u8(0x16);
        let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
        h.write_bytes(&len.to_le_bytes());
        h.write_bytes(text.as_bytes());
    } else {
        h.write_u8(0x04);
        h.write_bytes(&a.0.to_le_bytes());
    }
}

fn feed_wire_view_by_str_text(
    view: &SetPredWireView,
    h: &mut LocalSip128,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<()> {
    match view {
        SetPredWireView::Complete {
            cur,
            next,
            enabled_next,
            enabled_cur,
        } => {
            h.write_u8(0);
            let cur_len = u64::try_from(cur.len()).unwrap_or(u64::MAX);
            h.write_bytes(&cur_len.to_le_bytes());
            for slot in cur {
                match slot {
                    None => h.write_u8(0),
                    Some(v) => {
                        h.write_u8(1);
                        feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                    }
                }
            }
            match next {
                None => h.write_u8(0),
                Some(slots) => {
                    h.write_u8(1);
                    let nlen = u64::try_from(slots.len()).unwrap_or(u64::MAX);
                    h.write_bytes(&nlen.to_le_bytes());
                    for slot in slots {
                        match slot {
                            None => h.write_u8(0),
                            Some(v) => {
                                h.write_u8(1);
                                feed_value_by_str_text(
                                    v,
                                    h,
                                    intern,
                                    static_str_count,
                                    static_atom_count,
                                )?;
                            }
                        }
                    }
                }
            }
            match enabled_next {
                None => h.write_u8(0),
                Some((sid, slots)) => {
                    h.write_u8(1);
                    h.write_bytes(&sid.to_le_bytes());
                    let elen = u64::try_from(slots.len()).unwrap_or(u64::MAX);
                    h.write_bytes(&elen.to_le_bytes());
                    for slot in slots {
                        match slot {
                            None => h.write_u8(0),
                            Some(v) => {
                                h.write_u8(1);
                                feed_value_by_str_text(
                                    v,
                                    h,
                                    intern,
                                    static_str_count,
                                    static_atom_count,
                                )?;
                            }
                        }
                    }
                }
            }
            let eclen = u64::try_from(enabled_cur.len()).unwrap_or(u64::MAX);
            h.write_bytes(&eclen.to_le_bytes());
            for (sid, vals) in enabled_cur {
                h.write_bytes(&sid.to_le_bytes());
                let vlen = u64::try_from(vals.len()).unwrap_or(u64::MAX);
                h.write_bytes(&vlen.to_le_bytes());
                for v in vals {
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            }
        }
        SetPredWireView::PartialInit(slots) => {
            h.write_u8(1);
            let plen = u64::try_from(slots.len()).unwrap_or(u64::MAX);
            h.write_bytes(&plen.to_le_bytes());
            for slot in slots {
                match slot {
                    None => h.write_u8(0),
                    Some(v) => {
                        h.write_u8(1);
                        feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn feed_wire_locals_by_str_text(
    locals: &[(LocalId, SetPredWireBinding)],
    h: &mut LocalSip128,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<()> {
    let llen = u64::try_from(locals.len()).unwrap_or(u64::MAX);
    h.write_bytes(&llen.to_le_bytes());
    for (id, binding) in locals {
        h.write_bytes(&id.0.to_le_bytes());
        match binding {
            SetPredWireBinding::Val(v) => {
                h.write_u8(0);
                feed_structural_set_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
            }
            SetPredWireBinding::Call(c) => {
                h.write_u8(1);
                match c {
                    SetPredWireCallable::OpRef(op) => {
                        h.write_u8(0);
                        h.write_bytes(&op.0.to_le_bytes());
                    }
                    SetPredWireCallable::Lambda {
                        params,
                        body,
                        captured,
                    } => {
                        h.write_u8(1);
                        let plen = u64::try_from(params.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&plen.to_le_bytes());
                        for p in params {
                            h.write_bytes(&p.0.to_le_bytes());
                        }
                        let bbytes = body.to_semantic_bytes();
                        let bblen = u64::try_from(bbytes.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&bblen.to_le_bytes());
                        h.write_bytes(&bbytes);
                        feed_wire_locals_by_str_text(
                            captured,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                    }
                    SetPredWireCallable::LocalOp {
                        def,
                        captured,
                        siblings,
                    } => {
                        h.write_u8(2);
                        let dbytes = def.to_semantic_bytes();
                        let dblen = u64::try_from(dbytes.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&dblen.to_le_bytes());
                        h.write_bytes(&dbytes);
                        feed_wire_locals_by_str_text(
                            captured,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                        let slen = u64::try_from(siblings.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&slen.to_le_bytes());
                        for s in siblings {
                            let sbytes = s.to_semantic_bytes();
                            let sib_bytes_len = u64::try_from(sbytes.len()).unwrap_or(u64::MAX);
                            h.write_bytes(&sib_bytes_len.to_le_bytes());
                            h.write_bytes(&sbytes);
                        }
                    }
                }
            }
            SetPredWireBinding::Lazy {
                expr,
                captured,
                siblings,
                in_prime,
                memoize: _,
                enabled_scope_id,
                cached: _,
            } => {
                h.write_u8(2);
                let ebytes = expr.to_semantic_bytes();
                let expr_bytes_len = u64::try_from(ebytes.len()).unwrap_or(u64::MAX);
                h.write_bytes(&expr_bytes_len.to_le_bytes());
                h.write_bytes(&ebytes);
                feed_wire_locals_by_str_text(
                    captured,
                    h,
                    intern,
                    static_str_count,
                    static_atom_count,
                )?;
                let slen = u64::try_from(siblings.len()).unwrap_or(u64::MAX);
                h.write_bytes(&slen.to_le_bytes());
                for s in siblings {
                    let sbytes = s.to_semantic_bytes();
                    let sib_bytes_len = u64::try_from(sbytes.len()).unwrap_or(u64::MAX);
                    h.write_bytes(&sib_bytes_len.to_le_bytes());
                    h.write_bytes(&sbytes);
                }
                h.write_u8(u8::from(*in_prime));
                match enabled_scope_id {
                    None => h.write_u8(0),
                    Some(sid) => {
                        h.write_u8(1);
                        h.write_bytes(&sid.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

fn feed_structural_set_by_str_text(
    val: &Value,
    h: &mut LocalSip128,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<()> {
    match val {
        Value::LazySet(lazy) => {
            if !val.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canonical) = val.to_canonical()
            {
                feed_value_by_str_text(&canonical, h, intern, static_str_count, static_atom_count)
            } else {
                feed_lazy_set_by_str_text(lazy, h, intern, static_str_count, static_atom_count)
            }
        }
        _ => feed_value_by_str_text(val, h, intern, static_str_count, static_atom_count),
    }
}

#[allow(clippy::too_many_lines)]
fn feed_lazy_set_by_str_text(
    lazy: &LazySet,
    h: &mut LocalSip128,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<()> {
    h.write_u8(0x23);
    match lazy {
        LazySet::Builtin(b) => {
            h.write_u8(0);
            let tag = match b {
                BuiltinSet::Nat => 0u8,
                BuiltinSet::Int => 1,
                BuiltinSet::Str => 2,
                BuiltinSet::Real => 3,
                BuiltinSet::Any => 4,
            };
            h.write_u8(tag);
        }
        LazySet::Seq(seq) => {
            h.write_u8(1);
            feed_structural_set_by_str_text(seq, h, intern, static_str_count, static_atom_count)?;
        }
        LazySet::FuncSet { domain, codomain } => {
            h.write_u8(2);
            feed_structural_set_by_str_text(
                domain,
                h,
                intern,
                static_str_count,
                static_atom_count,
            )?;
            feed_structural_set_by_str_text(
                codomain,
                h,
                intern,
                static_str_count,
                static_atom_count,
            )?;
        }
        LazySet::RecordSet(fields) => {
            h.write_u8(3);
            let mut sorted: Vec<(StrId, &Value)> = fields.iter().map(|(k, v)| (*k, v)).collect();
            sorted.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for (k, v) in sorted {
                feed_str_id(h, k, intern, static_str_count);
                feed_structural_set_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
            }
        }
        LazySet::Subset(base) => {
            h.write_u8(4);
            feed_structural_set_by_str_text(base, h, intern, static_str_count, static_atom_count)?;
        }
        LazySet::Union(parts) => {
            h.write_u8(5);
            let len = u64::try_from(parts.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for p in parts.iter() {
                feed_structural_set_by_str_text(p, h, intern, static_str_count, static_atom_count)?;
            }
        }
        LazySet::Intersect(parts) => {
            h.write_u8(6);
            let len = u64::try_from(parts.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for p in parts.iter() {
                feed_structural_set_by_str_text(p, h, intern, static_str_count, static_atom_count)?;
            }
        }
        LazySet::Diff(lhs, rhs) => {
            h.write_u8(7);
            feed_structural_set_by_str_text(lhs, h, intern, static_str_count, static_atom_count)?;
            feed_structural_set_by_str_text(rhs, h, intern, static_str_count, static_atom_count)?;
        }
        LazySet::Cross(parts) => {
            h.write_u8(8);
            let len = u64::try_from(parts.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for p in parts.iter() {
                feed_structural_set_by_str_text(p, h, intern, static_str_count, static_atom_count)?;
            }
        }
        LazySet::SetPred { base, pred } => {
            h.write_u8(9);
            feed_structural_set_by_str_text(base, h, intern, static_str_count, static_atom_count)?;
            if let Some(repr) = pred.to_wire_repr() {
                let repr = alpha_normalize_set_pred_wire_repr(&repr);
                h.write_u8(1);
                let pat_bytes = repr.pattern.to_semantic_bytes();
                let plen = u64::try_from(pat_bytes.len()).unwrap_or(u64::MAX);
                h.write_bytes(&plen.to_le_bytes());
                h.write_bytes(&pat_bytes);
                let pred_bytes = repr.pred.to_semantic_bytes();
                let pred_len = u64::try_from(pred_bytes.len()).unwrap_or(u64::MAX);
                h.write_bytes(&pred_len.to_le_bytes());
                h.write_bytes(&pred_bytes);
                h.write_u8(u8::from(repr.in_prime));
                feed_wire_view_by_str_text(
                    &repr.view,
                    h,
                    intern,
                    static_str_count,
                    static_atom_count,
                )?;
                feed_wire_locals_by_str_text(
                    &repr.captured_locals,
                    h,
                    intern,
                    static_str_count,
                    static_atom_count,
                )?;
                let slen = u64::try_from(repr.solver_let_seqs.len()).unwrap_or(u64::MAX);
                h.write_bytes(&slen.to_le_bytes());
                for &seq in &repr.solver_let_seqs {
                    h.write_bytes(&seq.to_le_bytes());
                }
                feed_atom_perm_by_str_text(&repr.atom_perm, h, intern, static_atom_count);
            } else {
                h.write_u8(0);
                let tag = u64::try_from(pred.identity_tag()).unwrap_or(u64::MAX);
                h.write_bytes(&tag.to_le_bytes());
            }
        }
        LazySet::Unnorm { items, .. } => {
            h.write_u8(10);
            let len = u64::try_from(items.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for p in items.iter() {
                feed_structural_set_by_str_text(p, h, intern, static_str_count, static_atom_count)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn feed_value_by_str_text(
    val: &Value,
    h: &mut LocalSip128,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> eistla_ir::EvalResult<()> {
    match val {
        Value::Bool(b) => {
            h.write_u8(0x01);
            h.write_u8(u8::from(*b));
        }
        Value::Int(n) => {
            h.write_u8(0x02);
            h.write_bytes(&n.to_le_bytes());
        }
        Value::Real(num, den) => {
            h.write_u8(0x14);
            h.write_bytes(&num.to_le_bytes());
            h.write_bytes(&den.to_le_bytes());
        }
        Value::Infinity(neg) => {
            h.write_u8(0x15);
            h.write_u8(u8::from(*neg));
        }
        Value::Str(s) => feed_str_id(h, *s, intern, static_str_count),
        Value::Atom(a) => feed_atom_id(h, *a, intern, static_atom_count),
        Value::AtomSet(mask) => {
            if is_dyn_atom_set(*mask, static_atom_count) {
                h.write_u8(0x07);
                let elems = atom_set_sorted_elems(*mask, intern, static_atom_count);
                let len = u64::try_from(elems.len()).unwrap_or(u64::MAX);
                h.write_bytes(&len.to_le_bytes());
                for a in elems {
                    feed_atom_id(h, a, intern, static_atom_count);
                }
            } else {
                h.write_u8(0x05);
                h.write_bytes(&mask.to_le_bytes());
            }
        }
        Value::IntRange(lo, hi) => {
            h.write_u8(0x06);
            h.write_bytes(&lo.to_le_bytes());
            h.write_bytes(&hi.to_le_bytes());
        }
        Value::Set(items) => {
            h.write_u8(0x07);
            let mut sorted: Vec<&Value> = items.iter().collect();
            sorted.sort_by(|x, y| {
                cmp_value_by_str_text(x, y, intern, static_str_count, static_atom_count)
            });
            let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for item in sorted {
                feed_value_by_str_text(item, h, intern, static_str_count, static_atom_count)?;
            }
        }
        Value::Seq(items) => {
            h.write_u8(0x08);
            let len = u64::try_from(items.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for item in items.iter() {
                feed_value_by_str_text(item, h, intern, static_str_count, static_atom_count)?;
            }
        }
        Value::Record(fields) => {
            if fields.iter().all(|(k, _)| k.0 < static_str_count) {
                h.write_u8(0x09);
                let len = u64::try_from(fields.len()).unwrap_or(u64::MAX);
                h.write_bytes(&len.to_le_bytes());
                for (k, v) in fields.iter() {
                    h.write_bytes(&k.0.to_le_bytes());
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            } else {
                h.write_u8(0x19);
                let mut sorted: Vec<(StrId, &Value)> =
                    fields.iter().map(|(k, v)| (*k, v)).collect();
                sorted.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
                let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
                h.write_bytes(&len.to_le_bytes());
                for (k, v) in sorted {
                    feed_str_id(h, k, intern, static_str_count);
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            }
        }
        Value::AtomFunc(entries) => {
            if entries.iter().all(|(k, _)| k.0 < static_atom_count) {
                h.write_u8(0x0A);
                let len = u64::try_from(entries.len()).unwrap_or(u64::MAX);
                h.write_bytes(&len.to_le_bytes());
                for (k, v) in entries.iter() {
                    h.write_bytes(&k.0.to_le_bytes());
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            } else {
                h.write_u8(0x1A);
                let mut sorted: Vec<(AtomId, &Value)> =
                    entries.iter().map(|(k, v)| (*k, v)).collect();
                sorted.sort_by(|x, y| cmp_atom_by_text(x.0, y.0, intern, static_atom_count));
                let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
                h.write_bytes(&len.to_le_bytes());
                for (k, v) in sorted {
                    feed_atom_id(h, k, intern, static_atom_count);
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            }
        }
        Value::Func(entries) => {
            h.write_u8(0x0B);
            let mut sorted: Vec<(&Value, &Value)> = entries.iter().map(|(k, v)| (k, v)).collect();
            sorted.sort_by(|x, y| {
                cmp_value_by_str_text(x.0, y.0, intern, static_str_count, static_atom_count)
            });
            let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for (k, v) in sorted {
                feed_value_by_str_text(k, h, intern, static_str_count, static_atom_count)?;
                feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
            }
        }
        Value::LazySet(lazy) => {
            if !val.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canonical) = val.to_canonical()
            {
                feed_value_by_str_text(&canonical, h, intern, static_str_count, static_atom_count)?;
            } else if val.allows_empty_cross_enum(Span::default()) {
                feed_lazy_set_by_str_text(lazy, h, intern, static_str_count, static_atom_count)?;
            } else {
                let canonical = val.to_canonical()?;
                feed_value_by_str_text(&canonical, h, intern, static_str_count, static_atom_count)?;
            }
        }
        Value::LazyFunc(lf) => {
            if let Some(canonical) = val.lazy_func_as_canonical_for_cmp() {
                feed_value_by_str_text(&canonical, h, intern, static_str_count, static_atom_count)?;
            } else if !lf
                .eval
                .domain()
                .exceeds_enum_limit(Span::default())
                .unwrap_or(true)
                && let Ok(canonical) = val.to_canonical_func(Span::default())
            {
                feed_value_by_str_text(&canonical, h, intern, static_str_count, static_atom_count)?;
            } else if let Some((dom, base_val, mut eff_ov)) = val.unenum_const_lazy_func_parts() {
                h.write_u8(0x25);
                feed_structural_set_by_str_text(
                    dom,
                    h,
                    intern,
                    static_str_count,
                    static_atom_count,
                )?;
                feed_value_by_str_text(&base_val, h, intern, static_str_count, static_atom_count)?;
                eff_ov.sort_by(|(ka, _), (kb, _)| {
                    cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
                });
                let ov_len = u64::try_from(eff_ov.len()).unwrap_or(u64::MAX);
                h.write_bytes(&ov_len.to_le_bytes());
                for (k, v) in &eff_ov {
                    feed_value_by_str_text(k, h, intern, static_str_count, static_atom_count)?;
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            } else if lf.eval.domain().allows_empty_cross_enum(Span::default())
                && let Some(mut repr) = lf.to_wire_repr()
            {
                let norm_eval = alpha_normalize_lazy_func_eval_wire_repr(&repr.eval);
                h.write_u8(0x24);
                match &norm_eval {
                    LazyFuncEvalWireRepr::Const { domain, val } => {
                        h.write_u8(0);
                        feed_structural_set_by_str_text(
                            domain,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                        feed_value_by_str_text(
                            val,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                    }
                    LazyFuncEvalWireRepr::Lambda { domain, entries } => {
                        h.write_u8(1);
                        feed_structural_set_by_str_text(
                            domain,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                        let mut sorted_entries: Vec<&(Value, Value)> = entries.iter().collect();
                        sorted_entries.sort_by(|(ka, _), (kb, _)| {
                            cmp_value_by_str_text(
                                ka,
                                kb,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )
                        });
                        let elen = u64::try_from(sorted_entries.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&elen.to_le_bytes());
                        for (k, v) in sorted_entries {
                            feed_value_by_str_text(
                                k,
                                h,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )?;
                            feed_value_by_str_text(
                                v,
                                h,
                                intern,
                                static_str_count,
                                static_atom_count,
                            )?;
                        }
                    }
                    LazyFuncEvalWireRepr::Runtime {
                        domain,
                        self_local,
                        binders,
                        body,
                        view,
                        in_prime,
                        captured_locals,
                        solver_let_seqs,
                        atom_perm,
                    } => {
                        h.write_u8(2);
                        feed_structural_set_by_str_text(
                            domain,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                        match self_local {
                            None => h.write_u8(0),
                            Some(id) => {
                                h.write_u8(1);
                                h.write_bytes(&id.0.to_le_bytes());
                            }
                        }
                        let blen = u64::try_from(binders.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&blen.to_le_bytes());
                        for b in binders {
                            let bbytes = b.pattern.to_semantic_bytes();
                            let binder_bytes_len = u64::try_from(bbytes.len()).unwrap_or(u64::MAX);
                            h.write_bytes(&binder_bytes_len.to_le_bytes());
                            h.write_bytes(&bbytes);
                        }
                        let body_bytes = body.to_semantic_bytes();
                        let body_len = u64::try_from(body_bytes.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&body_len.to_le_bytes());
                        h.write_bytes(&body_bytes);
                        h.write_u8(u8::from(*in_prime));
                        feed_wire_view_by_str_text(
                            view,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                        feed_wire_locals_by_str_text(
                            captured_locals,
                            h,
                            intern,
                            static_str_count,
                            static_atom_count,
                        )?;
                        let slen = u64::try_from(solver_let_seqs.len()).unwrap_or(u64::MAX);
                        h.write_bytes(&slen.to_le_bytes());
                        for &seq in solver_let_seqs {
                            h.write_bytes(&seq.to_le_bytes());
                        }
                        feed_atom_perm_by_str_text(atom_perm, h, intern, static_atom_count);
                    }
                }
                repr.overrides.sort_by(|(ka, _), (kb, _)| {
                    cmp_value_by_str_text(ka, kb, intern, static_str_count, static_atom_count)
                });
                let ov_len = u64::try_from(repr.overrides.len()).unwrap_or(u64::MAX);
                h.write_bytes(&ov_len.to_le_bytes());
                for (k, v) in &repr.overrides {
                    feed_value_by_str_text(k, h, intern, static_str_count, static_atom_count)?;
                    feed_value_by_str_text(v, h, intern, static_str_count, static_atom_count)?;
                }
            } else {
                let canonical = val.to_canonical_func(Span::default())?;
                feed_value_by_str_text(&canonical, h, intern, static_str_count, static_atom_count)?;
            }
        }
    }
    Ok(())
}

struct LocalSip128 {
    a: LocalSip24,
    b: LocalSip24,
}

impl LocalSip128 {
    const fn new() -> Self {
        Self {
            a: LocalSip24::new(0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908),
            b: LocalSip24::new(0x1f1e_1d1c_1b1a_1918, 0x2f2e_2d2c_2b2a_2928),
        }
    }

    fn write_u8(&mut self, byte: u8) {
        self.a.write(&[byte]);
        self.b.write(&[byte]);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.a.write(bytes);
        self.b.write(bytes);
    }

    fn finish(self) -> u128 {
        let lo = self.a.finish();
        let hi = self.b.finish();
        (u128::from(hi) << 64) | u128::from(lo)
    }
}

#[derive(Clone, Copy)]
struct LocalSip24 {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    buf: u64,
    buf_len: usize,
    total_len: usize,
}

impl LocalSip24 {
    const fn new(k0: u64, k1: u64) -> Self {
        Self {
            v0: 0x736f_6d65_7073_6575 ^ k0,
            v1: 0x646f_7261_6e64_6f6d ^ k1,
            v2: 0x6c79_6765_6e65_7261 ^ k0,
            v3: 0x7465_6462_7974_6573 ^ k1,
            buf: 0,
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    const fn sipround(&mut self) {
        self.v0 = self.v0.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(13);
        self.v1 ^= self.v0;
        self.v0 = self.v0.rotate_left(32);
        self.v2 = self.v2.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(16);
        self.v3 ^= self.v2;
        self.v0 = self.v0.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(21);
        self.v3 ^= self.v0;
        self.v2 = self.v2.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(17);
        self.v1 ^= self.v2;
        self.v2 = self.v2.rotate_left(32);
    }

    fn write(&mut self, bytes: &[u8]) {
        self.total_len = self.total_len.wrapping_add(bytes.len());
        for &b in bytes {
            self.buf |= u64::from(b) << (self.buf_len * 8);
            self.buf_len += 1;
            if self.buf_len == 8 {
                let m = self.buf;
                self.v3 ^= m;
                self.sipround();
                self.sipround();
                self.v0 ^= m;
                self.buf = 0;
                self.buf_len = 0;
            }
        }
    }

    fn finish(mut self) -> u64 {
        let b = u64::try_from(self.total_len).unwrap_or(u64::MAX) << 56;
        let last = self.buf | b;
        self.v3 ^= last;
        self.sipround();
        self.sipround();
        self.v0 ^= last;
        self.v2 ^= 0xff;
        self.sipround();
        self.sipround();
        self.sipround();
        self.sipround();
        self.v0 ^ self.v1 ^ self.v2 ^ self.v3
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::encode_state_with_intern;

    #[test]
    fn fp128_split_join_and_owner_partitioning() {
        let samples = [
            0u128,
            1u128,
            u128::from(u64::MAX),
            u128::from(u64::MAX) + 1,
            u128::MAX,
            0xdead_beef_cafe_babe_1234_5678_9abc_def0_u128,
        ];
        for fp in samples {
            let (lo, hi) = split_fp128(fp);
            assert_eq!(join_fp128(lo, hi), fp);
            assert_eq!(owner_for_fp(fp, 1), 0);
            assert_eq!(owner_for_fp(fp, 3), usize::try_from(fp % 3).unwrap());
            assert_eq!(owner_for_fp(fp, 4), usize::try_from(fp % 4).unwrap());
        }
        let seen_3: std::collections::BTreeSet<usize> =
            (0u128..12).map(|fp| owner_for_fp(fp, 3)).collect();
        assert_eq!(seen_3, [0, 1, 2].into_iter().collect());
        let seen_4: std::collections::BTreeSet<usize> =
            (0u128..12).map(|fp| owner_for_fp(fp, 4)).collect();
        assert_eq!(seen_4, [0, 1, 2, 3].into_iter().collect());
    }

    #[test]
    fn work_queue_pops_minimum_depth_first() {
        let mut q = WorkQueue::new();
        q.push(QueuedState {
            fp128: 30,
            depth: 3,
            state: State(Box::new([Value::Int(3)])),
        });
        q.push(QueuedState {
            fp128: 10,
            depth: 1,
            state: State(Box::new([Value::Int(1)])),
        });
        q.push(QueuedState {
            fp128: 11,
            depth: 1,
            state: State(Box::new([Value::Int(2)])),
        });
        assert_eq!(q.len, 3);
        assert_eq!(q.pop().unwrap().fp128, 10);
        assert_eq!(q.pop().unwrap().fp128, 11);
        assert_eq!(q.pop().unwrap().fp128, 30);
        assert!(q.pop().is_none());
        assert_eq!(q.len, 0);
    }

    #[test]
    fn shared_state_preserves_symmetry_representative_on_shorter_path() {
        let shared = SharedNodeState::new(3, 0, 123, InternTable::new(), 0);
        let s_a = State(Box::new([Value::Int(1)]));
        let s_b = State(Box::new([Value::Int(2)]));
        shared.ingest_state(42, 10, 1, 2, "A".to_owned(), s_a.clone());
        // Different un-permuted representative with same canonical fp128 at smaller depth
        // must NOT overwrite existing representative.
        shared.ingest_state(42, 11, 2, 1, "B".to_owned(), s_b);
        let (p_fp, p_node, label, st) = shared.lookup_parent(42).unwrap();
        assert_eq!(
            (p_fp, p_node, label.as_str(), st),
            (10, 1, "A", s_a.clone())
        );

        // Same un-permuted state at strictly smaller depth CAN shorten the trace.
        shared.ingest_state(42, 12, 2, 1, "C".to_owned(), s_a.clone());
        let (p_fp2, p_node2, label2, st2) = shared.lookup_parent(42).unwrap();
        assert_eq!((p_fp2, p_node2, label2.as_str(), st2), (12, 2, "C", s_a));
    }

    #[test]
    fn cluster_canonical_fp128_agrees_across_opposite_dynamic_str_orders() {
        let tbl_a = InternTable::from_seeded(&["static_k"], &[]);
        let static_cnt = u16::try_from(tbl_a.str_count()).unwrap();
        let a_static = tbl_a.intern_str("static_k");
        let a_alpha = tbl_a.intern_str("dyn_alpha");
        let a_beta = tbl_a.intern_str("dyn_beta");
        let a_field_one = tbl_a.intern_str("k_one");
        let a_field_two = tbl_a.intern_str("k_two");

        let tbl_b = InternTable::from_seeded(&["static_k"], &[]);
        let b_static = tbl_b.intern_str("static_k");
        let b_field_two = tbl_b.intern_str("k_two");
        let b_field_one = tbl_b.intern_str("k_one");
        let b_beta = tbl_b.intern_str("dyn_beta");
        let b_alpha = tbl_b.intern_str("dyn_alpha");
        assert_ne!(a_alpha, b_alpha);

        let rec_fn_a = Value::make_func(
            vec![
                (Value::Str(a_alpha), Value::Int(1)),
                (Value::Str(a_beta), Value::Int(2)),
            ],
            Span::default(),
        )
        .unwrap();
        let tuple_fn_a = Value::make_func(
            vec![
                (Value::Seq(Arc::from([Value::Str(a_alpha)])), Value::Int(10)),
                (Value::Seq(Arc::from([Value::Str(a_beta)])), Value::Int(20)),
            ],
            Span::default(),
        )
        .unwrap();
        assert!(matches!(tuple_fn_a, Value::Func(_)));
        let st_a = [
            Value::Str(a_alpha),
            Value::make_set(
                vec![Value::Str(a_alpha), Value::Str(a_beta)],
                Span::default(),
            )
            .unwrap(),
            Value::make_record(vec![
                (a_static, Value::Bool(true)),
                (a_field_one, Value::Str(a_alpha)),
                (a_field_two, Value::Str(a_beta)),
            ]),
            rec_fn_a,
            tuple_fn_a,
        ];
        let rec_fn_b = Value::make_func(
            vec![
                (Value::Str(b_alpha), Value::Int(1)),
                (Value::Str(b_beta), Value::Int(2)),
            ],
            Span::default(),
        )
        .unwrap();
        let tuple_fn_b = Value::make_func(
            vec![
                (Value::Seq(Arc::from([Value::Str(b_alpha)])), Value::Int(10)),
                (Value::Seq(Arc::from([Value::Str(b_beta)])), Value::Int(20)),
            ],
            Span::default(),
        )
        .unwrap();
        assert!(matches!(tuple_fn_b, Value::Func(_)));
        let st_b = [
            Value::Str(b_alpha),
            Value::make_set(
                vec![Value::Str(b_alpha), Value::Str(b_beta)],
                Span::default(),
            )
            .unwrap(),
            Value::make_record(vec![
                (b_static, Value::Bool(true)),
                (b_field_one, Value::Str(b_alpha)),
                (b_field_two, Value::Str(b_beta)),
            ]),
            rec_fn_b,
            tuple_fn_b,
        ];

        let hash_a = fingerprint_state_by_str_text(&st_a, &tbl_a, static_cnt, 0).unwrap();
        let hash_b = fingerprint_state_by_str_text(&st_b, &tbl_b, static_cnt, 0).unwrap();
        assert_eq!(hash_a, hash_b);
        assert_eq!(owner_for_fp(hash_a, 4), owner_for_fp(hash_b, 4));

        // Static-key records must hash identically to `State::fingerprint128`.
        let static_only_rec = [Value::make_record(vec![(a_static, Value::Int(7))])];
        let hash_rec_cluster =
            fingerprint_state_by_str_text(&static_only_rec, &tbl_a, static_cnt, 0).unwrap();
        let hash_rec_core = State(Box::new(static_only_rec)).fingerprint128().unwrap();
        assert_eq!(hash_rec_cluster, hash_rec_core);
    }

    struct SymCtx {
        intern: InternTable,
        cfg: eistla_ir::CfgFile,
        perms: Vec<eistla_ir::Perm>,
    }

    impl EvalContext for SymCtx {
        fn intern(&self) -> &InternTable {
            &self.intern
        }
        fn cfg(&self) -> &eistla_ir::CfgFile {
            &self.cfg
        }
        fn resolve_op(&self, op: OpId) -> OpId {
            op
        }
        fn const_value(&self, _cid: eistla_ir::ConstId) -> Option<&Value> {
            None
        }
        fn extern_value(&self, _eid: eistla_ir::ExternId) -> Option<&Value> {
            None
        }
        fn cached_const_op(&self, _op: OpId) -> Option<&Value> {
            None
        }
        fn shared_context(&self) -> Option<Arc<dyn EvalContext>> {
            None
        }
        fn symmetry_perms(&self) -> &[eistla_ir::Perm] {
            &self.perms
        }
        fn canonical_fp128(&self, state: &State) -> eistla_ir::EvalResult<u128> {
            let mut best = state.fingerprint128()?;
            for perm in &self.perms {
                let permuted = State(
                    state
                        .0
                        .iter()
                        .map(|v| v.permute(perm))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                );
                best = best.min(permuted.fingerprint128()?);
            }
            Ok(best)
        }
        fn random_element(&self, items: &[Value], _span: Span) -> eistla_ir::EvalResult<Value> {
            Ok(items[0].clone())
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cluster_canonical_fp128_symmetry_and_lazy_set_normalization() {
        let a0 = eistla_ir::AtomId(0);
        let a1 = eistla_ir::AtomId(1);
        let perms = vec![
            eistla_ir::Perm::identity(2),
            eistla_ir::Perm::from_mapping(vec![a1, a0]),
        ];

        let tbl_a = InternTable::from_seeded(&["static_k"], &["a0", "a1"]);
        let static_cnt = u16::try_from(tbl_a.str_count()).unwrap();
        let a_static = tbl_a.intern_str("static_k");
        let a_alpha = tbl_a.intern_str("dyn_alpha");
        let a_beta = tbl_a.intern_str("dyn_beta");
        let a_dyn_field = tbl_a.intern_str("f_dyn");

        let tbl_b = InternTable::from_seeded(&["static_k"], &["a0", "a1"]);
        let b_static = tbl_b.intern_str("static_k");
        let b_dyn_field = tbl_b.intern_str("f_dyn");
        let b_beta = tbl_b.intern_str("dyn_beta");
        let b_alpha = tbl_b.intern_str("dyn_alpha");

        let ctx_a = SymCtx {
            intern: tbl_a,
            cfg: eistla_ir::CfgFile::default(),
            perms: perms.clone(),
        };
        let ctx_b = SymCtx {
            intern: tbl_b,
            cfg: eistla_ir::CfgFile::default(),
            perms,
        };

        let make_sym_state = |first: StrId, second: StrId| {
            State(Box::new([
                Value::make_func(
                    vec![
                        (Value::Atom(a0), Value::Str(first)),
                        (Value::Atom(a1), Value::Str(second)),
                    ],
                    Span::default(),
                )
                .unwrap(),
                Value::make_set(vec![Value::Str(first), Value::Str(second)], Span::default())
                    .unwrap(),
            ]))
        };
        let static_atom_cnt = u16::try_from(ctx_a.intern().atom_count()).unwrap();
        let fwd_zero = cluster_canonical_fp128(
            &ctx_a,
            &make_sym_state(a_alpha, a_beta),
            static_cnt,
            static_atom_cnt,
        )
        .unwrap();
        let fwd_one = cluster_canonical_fp128(
            &ctx_a,
            &make_sym_state(a_beta, a_alpha),
            static_cnt,
            static_atom_cnt,
        )
        .unwrap();
        let rev_zero = cluster_canonical_fp128(
            &ctx_b,
            &make_sym_state(b_alpha, b_beta),
            static_cnt,
            static_atom_cnt,
        )
        .unwrap();
        let rev_one = cluster_canonical_fp128(
            &ctx_b,
            &make_sym_state(b_beta, b_alpha),
            static_cnt,
            static_atom_cnt,
        )
        .unwrap();
        assert_eq!(fwd_zero, fwd_one);
        assert_eq!(fwd_zero, rev_zero);
        assert_eq!(rev_zero, rev_one);

        // `[static_k : {}, f_dyn : {dyn_alpha}]` simplifies to `{}` (`AtomSet(0)`).
        let empty_rec_set_a = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (a_static, Value::AtomSet(0)),
            (
                a_dyn_field,
                Value::make_set(vec![Value::Str(a_alpha)], Span::default()).unwrap(),
            ),
        ]))));
        let empty_rec_set_b = Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from([
            (b_static, Value::AtomSet(0)),
            (
                b_dyn_field,
                Value::make_set(vec![Value::Str(b_alpha)], Span::default()).unwrap(),
            ),
        ]))));
        let empty_state = State(Box::new([Value::AtomSet(0)]));
        let fp_empty =
            cluster_canonical_fp128(&ctx_a, &empty_state, static_cnt, static_atom_cnt).unwrap();
        assert_eq!(
            cluster_canonical_fp128(
                &ctx_a,
                &State(Box::new([empty_rec_set_a])),
                static_cnt,
                static_atom_cnt,
            )
            .unwrap(),
            fp_empty
        );
        assert_eq!(
            cluster_canonical_fp128(
                &ctx_b,
                &State(Box::new([empty_rec_set_b])),
                static_cnt,
                static_atom_cnt,
            )
            .unwrap(),
            fp_empty
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn cluster_canonical_fp128_agrees_across_gt_64_dynamic_atoms() {
        let static_str_cnt = 0u16;
        let static_atom_cnt = 1u16; // AtomId(0) is static "MV"

        // Node A interns dyn_0..dyn_69 in forward order so dyn_0, dyn_1 have AtomId < 64
        // (represented as Value::AtomSet), while dyn_65 has AtomId >= 64 (Value::Set).
        let intern_a = InternTable::from_seeded(&[], &["MV"]);
        let mut atoms_a = Vec::new();
        for i in 0..70 {
            atoms_a.push(intern_a.intern_atom(&format!("dyn_{i:02}")));
        }

        // Node B interns in reverse order so dyn_0, dyn_1 have AtomId >= 64 (Value::Set)!
        let intern_b = InternTable::from_seeded(&[], &["MV"]);
        let mut atoms_b_rev = Vec::new();
        for i in (0..70).rev() {
            atoms_b_rev.push(intern_b.intern_atom(&format!("dyn_{i:02}")));
        }
        let atoms_b: Vec<eistla_ir::AtomId> = atoms_b_rev.into_iter().rev().collect();

        let make_ctx = |intern: InternTable| SymCtx {
            intern,
            cfg: eistla_ir::CfgFile::default(),
            perms: Vec::new(),
        };
        let ctx_a = make_ctx(intern_a);
        let ctx_b = make_ctx(intern_b);

        // 1. Pair {dyn_00, dyn_01}: AtomSet on Node A vs Set on Node B.
        let pair_a = Value::make_set(
            vec![Value::Atom(atoms_a[0]), Value::Atom(atoms_a[1])],
            Span::default(),
        )
        .unwrap();
        let pair_b = Value::make_set(
            vec![Value::Atom(atoms_b[0]), Value::Atom(atoms_b[1])],
            Span::default(),
        )
        .unwrap();
        assert!(matches!(pair_a, Value::AtomSet(_)));
        assert!(matches!(pair_b, Value::Set(_)));

        let fp_pair_a = cluster_canonical_fp128(
            &ctx_a,
            &State(Box::new([pair_a.clone()])),
            static_str_cnt,
            static_atom_cnt,
        )
        .unwrap();
        let fp_pair_b = cluster_canonical_fp128(
            &ctx_b,
            &State(Box::new([pair_b.clone()])),
            static_str_cnt,
            static_atom_cnt,
        )
        .unwrap();
        assert_eq!(fp_pair_a, fp_pair_b);

        // 2. Nested set {{dyn_00, dyn_01}, {1, 2}}: exercises cmp_value_by_str_text ranking!
        let ints = Value::Set(Arc::from([Value::Int(1), Value::Int(2)]));
        let nested_a =
            Value::make_set(vec![pair_a.clone(), ints.clone()], Span::default()).unwrap();
        let nested_b = Value::make_set(vec![pair_b.clone(), ints], Span::default()).unwrap();
        assert_eq!(
            cluster_canonical_fp128(
                &ctx_a,
                &State(Box::new([nested_a])),
                static_str_cnt,
                static_atom_cnt
            )
            .unwrap(),
            cluster_canonical_fp128(
                &ctx_b,
                &State(Box::new([nested_b])),
                static_str_cnt,
                static_atom_cnt
            )
            .unwrap()
        );

        // 3. Full >64 dynamic atom set {MV, dyn_00..dyn_69}: matches across opposite intern orders.
        let mut full_items_a = vec![Value::Atom(eistla_ir::AtomId(0))];
        full_items_a.extend(atoms_a.iter().copied().map(Value::Atom));
        let full_a = Value::make_set(full_items_a, Span::default()).unwrap();

        let mut full_items_b = vec![Value::Atom(eistla_ir::AtomId(0))];
        full_items_b.extend(atoms_b.iter().copied().map(Value::Atom));
        let full_b = Value::make_set(full_items_b, Span::default()).unwrap();

        assert_eq!(
            cluster_canonical_fp128(
                &ctx_a,
                &State(Box::new([full_a.clone()])),
                static_str_cnt,
                static_atom_cnt
            )
            .unwrap(),
            cluster_canonical_fp128(
                &ctx_b,
                &State(Box::new([full_b.clone()])),
                static_str_cnt,
                static_atom_cnt
            )
            .unwrap()
        );

        // 4. Cross-node codec round-trip: Node B encodes TAG_SET(pair_b), Node A decodes as AtomSet!
        let encoded_b = crate::codec::encode_value_with_intern_vocab(
            &pair_b,
            &ctx_b.intern,
            static_str_cnt,
            static_atom_cnt,
        )
        .unwrap();
        let decoded_on_a =
            crate::codec::decode_value_with_intern(&encoded_b, &ctx_a.intern).unwrap();
        assert_eq!(decoded_on_a, pair_a);

        // And Node A encodes AtomSet(pair_a), Node B decodes as Value::Set!
        let encoded_a = crate::codec::encode_value_with_intern_vocab(
            &pair_a,
            &ctx_a.intern,
            static_str_cnt,
            static_atom_cnt,
        )
        .unwrap();
        let decoded_on_b =
            crate::codec::decode_value_with_intern(&encoded_a, &ctx_b.intern).unwrap();
        assert_eq!(decoded_on_b, pair_b);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn stream_states_tracks_pending_work_until_batch_ingested() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let shared = Arc::new(SharedNodeState::new(2, 0, 77, InternTable::new(), 0));
        shared.pending_work.store(0, Ordering::SeqCst);
        let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let addr = std_listener.local_addr().unwrap();

        let fp_a = 2u128 << 64;
        let fp_b = 4u128 << 64;
        assert_eq!(owner_for_fp(fp_a, 2), 0);
        assert_eq!(owner_for_fp(fp_b, 2), 0);
        let shard_a = usize::try_from((fp_a >> 64) & 63).unwrap();
        let shard_b = usize::try_from((fp_b >> 64) & 63).unwrap();
        assert_ne!(shard_a, shard_b);

        let st_a = State(Box::new([Value::Int(1)]));
        let st_b = State(Box::new([Value::Int(2)]));
        let bytes_a = encode_state_with_intern(&st_a, &shared.intern, 0).unwrap();
        let bytes_b = encode_state_with_intern(&st_b, &shared.intern, 0).unwrap();

        let server_shared = Arc::clone(&shared);
        let mut shutdown_rx = shared.subscribe_shutdown();
        let srv = rt.spawn(async move {
            let tokio_listener = TokioTcpListener::from_std(std_listener).unwrap();
            let svc = ClusterServiceServer::new(ClusterRpcServer {
                shared: server_shared,
            });
            Server::builder()
                .add_service(svc)
                .serve_with_incoming_shutdown(TcpListenerStream::new(tokio_listener), async move {
                    wait_for_shutdown(&mut shutdown_rx).await;
                })
                .await
        });

        let mut client = rt.block_on(async {
            let ep = Endpoint::from_shared(format!("http://{addr}")).unwrap();
            let channel = ep.connect().await.unwrap();
            ClusterServiceClient::new(channel)
        });

        let (slo, shi) = split_fp128(fp_a);
        let (blo, bhi) = split_fp128(fp_b);
        let make_item = |lo, hi, enc: Vec<u8>| StateItem {
            fp128_lo: lo,
            fp128_hi: hi,
            parent_fp128_lo: 0,
            parent_fp128_hi: 0,
            parent_node: 0,
            depth: 1,
            action_label: "Step".to_owned(),
            encoded_state: enc,
            skip_enqueue: false,
            inv_checked: false,
            register_updates: Vec::new(),
        };

        // Hold second item's shard mutex on the sync thread while background RPC ingests item 0.
        let guard = shared.shards[shard_b].0.lock().unwrap();
        let mut stream_client = client.clone();
        let batch_items = vec![
            make_item(slo, shi, bytes_a.clone()),
            make_item(blo, bhi, bytes_b),
        ];
        let call_task = rt.spawn(async move {
            let (tx, rx) = mpsc::channel(4);
            tx.send(StateBatch {
                sender_node: 1,
                batch_seq: 1,
                items: batch_items,
            })
            .await
            .unwrap();
            drop(tx);
            stream_client.stream_states(ReceiverStream::new(rx)).await
        });

        for _ in 0..500 {
            if shared.work_queue.lock().unwrap().len == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(shared.work_queue.lock().unwrap().len, 1);
        assert_eq!(shared.distinct_count.load(Ordering::SeqCst), 1);
        let mid_snap = shared.snapshot();
        assert_eq!(
            mid_snap.active_workers, 2,
            "pending_work must equal 1 queued + 1 in-flight batch RPC guard while ingestion is in progress: {mid_snap:?}"
        );
        assert_eq!(
            mid_snap.recv_count, 0,
            "recv_count must not advance before batch completes"
        );
        drop(guard);

        rt.block_on(async move {
            let ack = call_task.await.unwrap().unwrap().into_inner();
            assert_eq!(ack.batches_acked, 1);
            assert_eq!(ack.states_acked, 2);
            let done_snap = shared.snapshot();
            assert_eq!(done_snap.active_workers, 2);
            assert_eq!(done_snap.recv_count, 2);
            assert_eq!(done_snap.distinct_count, 2);

            // Misrouted item decrements RPC guard back to 2 and returns InvalidArgument.
            let (bad_tx, bad_rx) = mpsc::channel(2);
            bad_tx
                .send(StateBatch {
                    sender_node: 1,
                    batch_seq: 2,
                    items: vec![make_item(1, 0, bytes_a)],
                })
                .await
                .unwrap();
            drop(bad_tx);
            let bad_err = client
                .stream_states(ReceiverStream::new(bad_rx))
                .await
                .unwrap_err();
            assert_eq!(bad_err.code(), tonic::Code::InvalidArgument);
            assert_eq!(shared.snapshot().active_workers, 2);

            // Corrupt payload also decrements pending_work back to 2 and returns InvalidArgument.
            let (corrupt_tx, corrupt_rx) = mpsc::channel(2);
            corrupt_tx
                .send(StateBatch {
                    sender_node: 1,
                    batch_seq: 3,
                    items: vec![make_item(slo, shi, vec![0xff, 0xff])],
                })
                .await
                .unwrap();
            drop(corrupt_tx);
            let corrupt_err = client
                .stream_states(ReceiverStream::new(corrupt_rx))
                .await
                .unwrap_err();
            assert_eq!(corrupt_err.code(), tonic::Code::InvalidArgument);
            assert_eq!(shared.snapshot().active_workers, 2);

            shared.trigger_shutdown();
            let _ = srv.await;
        });
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn stream_states_updates_recv_count_before_releasing_pending_work() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let shared = Arc::new(SharedNodeState::new(2, 0, 77, InternTable::new(), 0));
        let fp_a = 2u128 << 64;
        let bytes_a =
            encode_state_with_intern(&State(Box::new([Value::Int(1)])), &shared.intern, 0).unwrap();
        // Pre-seed fp_a so incoming duplicate batches never enqueue new work.
        shared.ingest_state(
            fp_a,
            0,
            0,
            0,
            "Init".to_owned(),
            State(Box::new([Value::Int(1)])),
        );
        shared.work_queue.lock().unwrap().len = 0;
        shared.pending_work.store(0, Ordering::SeqCst);

        let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let addr = std_listener.local_addr().unwrap();
        let server_shared = Arc::clone(&shared);
        let mut shutdown_rx = shared.subscribe_shutdown();
        let srv = rt.spawn(async move {
            let tokio_listener = TokioTcpListener::from_std(std_listener).unwrap();
            let svc = ClusterServiceServer::new(ClusterRpcServer {
                shared: server_shared,
            });
            Server::builder()
                .add_service(svc)
                .serve_with_incoming_shutdown(TcpListenerStream::new(tokio_listener), async move {
                    wait_for_shutdown(&mut shutdown_rx).await;
                })
                .await
        });
        let mut client = rt.block_on(async {
            let ep = Endpoint::from_shared(format!("http://{addr}")).unwrap();
            ClusterServiceClient::new(ep.connect().await.unwrap())
        });

        let (slo, shi) = split_fp128(fp_a);
        let completed_batches = Arc::new(AtomicUsize::new(0));
        let stop_watch = Arc::new(AtomicBool::new(false));
        let (ws, wc, wst) = (
            Arc::clone(&shared),
            Arc::clone(&completed_batches),
            Arc::clone(&stop_watch),
        );
        let watcher = std::thread::spawn(move || {
            while !wst.load(Ordering::SeqCst) {
                if ws.pending_work.load(Ordering::SeqCst) == 1 {
                    let target_min =
                        u64::try_from(wc.load(Ordering::SeqCst) + 1).expect("batch count fits u64");
                    while ws.pending_work.load(Ordering::SeqCst) > 0 {
                        std::hint::spin_loop();
                    }
                    let rc = ws.recv_count.load(Ordering::SeqCst);
                    assert!(rc >= target_min, "recv_count={rc} < expected={target_min}");
                } else {
                    std::hint::spin_loop();
                }
            }
        });

        rt.block_on(async move {
            for seq in 1u64..=300 {
                let (tx, rx) = mpsc::channel(2);
                tx.send(StateBatch {
                    sender_node: 1,
                    batch_seq: seq,
                    items: vec![StateItem {
                        fp128_lo: slo,
                        fp128_hi: shi,
                        parent_fp128_lo: 0,
                        parent_fp128_hi: 0,
                        parent_node: 0,
                        depth: 1,
                        action_label: "Dup".to_owned(),
                        encoded_state: bytes_a.clone(),
                        skip_enqueue: false,
                        inv_checked: false,
                        register_updates: Vec::new(),
                    }],
                })
                .await
                .unwrap();
                drop(tx);
                let ack = client
                    .stream_states(ReceiverStream::new(rx))
                    .await
                    .unwrap()
                    .into_inner();
                assert_eq!(ack.states_acked, 1);
                completed_batches.fetch_add(1, Ordering::SeqCst);
            }
            stop_watch.store(true, Ordering::SeqCst);
            watcher.join().unwrap();
            assert_eq!(shared.recv_count.load(Ordering::SeqCst), 300);
            shared.trigger_shutdown();
            let _ = srv.await;
        });
    }

    #[test]
    fn round15_ingest_state_shortens_only_when_unpermuted_state_matches() {
        let shared = SharedNodeState::new(1, 0, 9, InternTable::new(), 0);
        let fp = 5u128 << 64;
        let s1 = State(Box::new([Value::Int(1), Value::Int(2)]));
        let s2 = State(Box::new([Value::Int(2), Value::Int(1)]));

        shared.ingest_state(fp, 100, 1, 3, "Step3".to_owned(), s1.clone());
        // Different un-permuted state under same canonical SYMMETRY fp must NOT shorten parent.
        shared.ingest_state(fp, 200, 2, 1, "MismatchShort".to_owned(), s2);
        let p_after_mismatch = shared.lookup_parent(fp).expect("parent present");
        assert_eq!(p_after_mismatch.0, 100);
        assert_eq!(p_after_mismatch.1, 1);
        assert_eq!(p_after_mismatch.2, "Step3");
        assert_eq!(p_after_mismatch.3, s1);

        // Exact matching state at smaller depth MUST shorten parent pointer.
        shared.ingest_state(fp, 300, 3, 2, "ExactShort".to_owned(), s1.clone());
        let p_after_match = shared.lookup_parent(fp).expect("parent present");
        assert_eq!(p_after_match.0, 300);
        assert_eq!(p_after_match.1, 3);
        assert_eq!(p_after_match.2, "ExactShort");
        assert_eq!(p_after_match.3, s1);
    }

    struct OverrideCtx {
        sym: SymCtx,
        from: OpId,
        to: OpId,
    }

    impl EvalContext for OverrideCtx {
        fn intern(&self) -> &InternTable {
            self.sym.intern()
        }
        fn cfg(&self) -> &eistla_ir::CfgFile {
            self.sym.cfg()
        }
        fn resolve_op(&self, op: OpId) -> OpId {
            if op == self.from { self.to } else { op }
        }
        fn const_value(&self, cid: eistla_ir::ConstId) -> Option<&Value> {
            self.sym.const_value(cid)
        }
        fn extern_value(&self, eid: eistla_ir::ExternId) -> Option<&Value> {
            self.sym.extern_value(eid)
        }
        fn cached_const_op(&self, op: OpId) -> Option<&Value> {
            self.sym.cached_const_op(op)
        }
        fn symmetry_perms(&self) -> &[eistla_ir::Perm] {
            self.sym.symmetry_perms()
        }
        fn canonical_fp128(&self, state: &State) -> eistla_ir::EvalResult<u128> {
            self.sym.canonical_fp128(state)
        }
        fn random_element(&self, items: &[Value], span: Span) -> eistla_ir::EvalResult<Value> {
            self.sym.random_element(items, span)
        }
        fn tlc_get(&self, reg: i64, span: Span) -> eistla_ir::EvalResult<Value> {
            self.sym.tlc_get(reg, span)
        }
        fn tlc_set(&self, reg: i64, val: Value, span: Span) -> eistla_ir::EvalResult<Value> {
            self.sym.tlc_set(reg, val, span)
        }
        fn tlc_registers_snapshot(&self) -> Vec<(i64, Value)> {
            self.sym.tlc_registers_snapshot()
        }
        fn tlc_registers_restore(&self, regs: &[(i64, Value)]) {
            self.sym.tlc_registers_restore(regs);
        }
        fn tlc_get_str(&self, key: &str, span: Span) -> eistla_ir::EvalResult<Value> {
            self.sym.tlc_get_str(key, span)
        }
        fn tlc_get_str_with_prime(
            &self,
            key: &str,
            in_prime: bool,
            span: Span,
        ) -> eistla_ir::EvalResult<Value> {
            self.sym.tlc_get_str_with_prime(key, in_prime, span)
        }
        fn tlc_cache_get(&self, site: u64, closure: &Value) -> Option<Value> {
            self.sym.tlc_cache_get(site, closure)
        }
        fn tlc_cache_insert(&self, site: u64, closure: Value, val: Value) {
            self.sym.tlc_cache_insert(site, closure, val);
        }
        fn tlc_set_str(&self, key: &str, val: Value, span: Span) -> eistla_ir::EvalResult<Value> {
            self.sym.tlc_set_str(key, val, span)
        }
        fn tlc_request_exit(&self) {
            self.sym.tlc_request_exit();
        }
        fn tlc_exit_requested(&self) -> bool {
            self.sym.tlc_exit_requested()
        }
        fn java_time(&self) -> i64 {
            self.sym.java_time()
        }
        fn tlc_fp(&self, val: &Value, span: Span) -> eistla_ir::EvalResult<i64> {
            self.sym.tlc_fp(val, span)
        }
        fn next_rng_u64(&self) -> u64 {
            self.sym.next_rng_u64()
        }
        fn rng_seed(&self) -> u64 {
            self.sym.rng_seed()
        }
    }

    #[test]
    fn round16_extract_init_plan_resolves_op_and_falls_back_on_and() {
        let ctx = OverrideCtx {
            sym: SymCtx {
                intern: InternTable::new(),
                cfg: eistla_ir::CfgFile::default(),
                perms: Vec::new(),
            },
            from: OpId(1),
            to: OpId(5),
        };
        let sp = Span::default();
        let op_expr = HirExpr::OpCall {
            op: OpId(1),
            args: Vec::new(),
            span: sp,
        };
        assert!(matches!(
            extract_init_plan(&ctx, &op_expr),
            InitPlan::Op(OpId(5))
        ));

        let and_expr = HirExpr::And(vec![HirExpr::Bool(true)], sp);
        assert!(matches!(
            extract_init_plan(&ctx, &and_expr),
            InitPlan::Expr(HirExpr::And(_, _))
        ));
    }

    #[test]
    fn iter7_first_visit_provenance_survives_shorter_path_and_visited_only_visibility() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let shared = Arc::new(SharedNodeState::new(3, 1, 9, InternTable::new(), 0));
        let srv = ClusterRpcServer {
            shared: Arc::clone(&shared),
        };

        // 1. Shorter-depth re-visit updates shortest-path parent for trace reconstruction
        //    while keeping immutable first_parent_* provenance for pre-exit duplicate detection.
        let fp = 7u128 << 64;
        let st = State(Box::new([Value::Int(99)]));
        assert!(shared.ingest_state(fp, 1000, 2, 2, "StepD2".to_owned(), st.clone()));
        assert!(!shared.ingest_state(fp, 2000, 0, 1, "StepD1".to_owned(), st));

        let (p_fp, p_node, p_lbl, _) = shared.lookup_parent(fp).expect("parent present");
        assert_eq!((p_fp, p_node, p_lbl.as_str()), (2000, 0, "StepD1"));

        let (lo, hi) = split_fp128(fp);
        let resp = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: lo,
                fp128_hi: hi,
            })))
            .unwrap()
            .into_inner();
        assert!(resp.found);
        assert!(resp.in_visited);
        assert!(!resp.inv_checked);
        assert_eq!(join_fp128(resp.parent_fp128_lo, resp.parent_fp128_hi), 2000);
        assert_eq!(resp.parent_node, 0);
        assert_eq!(
            join_fp128(resp.first_parent_fp128_lo, resp.first_parent_fp128_hi),
            1000
        );
        assert_eq!(resp.first_parent_node, 2);
        assert!(!resp.first_is_init);

        // 2. ingest_visited_only populates shard.visited without shard.parents;
        //    fetch_parent reports found=false, in_visited=true, inv_checked=true.
        let fp_vo = 8u128 << 64;
        shared.ingest_visited_only(fp_vo);
        assert!(shared.lookup_parent(fp_vo).is_none());
        let (vlo, vhi) = split_fp128(fp_vo);
        let resp_vo = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: vlo,
                fp128_hi: vhi,
            })))
            .unwrap()
            .into_inner();
        assert!(!resp_vo.found);
        assert!(resp_vo.in_visited);
        assert!(resp_vo.inv_checked);

        // 3. Init states record first_is_init=true and inv_checked=true.
        let fp_init = 9u128 << 64;
        assert!(shared.ingest_state(
            fp_init,
            0,
            u32::MAX,
            0,
            INIT_LABEL.to_owned(),
            State(Box::new([Value::Int(0)])),
        ));
        let (ilo, ihi) = split_fp128(fp_init);
        let resp_init = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: ilo,
                fp128_hi: ihi,
            })))
            .unwrap()
            .into_inner();
        assert!(resp_init.found);
        assert!(resp_init.in_visited);
        assert!(resp_init.first_is_init);
        assert!(resp_init.inv_checked);
    }

    #[test]
    fn iter8_local_admission_and_inv_checked_tracking() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let shared = Arc::new(SharedNodeState::new(3, 1, 9, InternTable::new(), 0));
        let srv = ClusterRpcServer {
            shared: Arc::clone(&shared),
        };
        let fp = 7u128 << 64;
        let st = State(Box::new([Value::Int(99)]));
        assert!(shared.ingest_state(fp, 1000, 2, 2, "StepD2".to_owned(), st));

        let fp_local = 10u128 << 64;
        let st_local = State(Box::new([Value::Int(42)]));
        let (is_new, needs_check) = shared.admit_local_state(
            fp_local,
            0,
            u32::MAX,
            1,
            "StepLocal".to_owned(),
            st_local,
            true,
        );
        assert_eq!((is_new, needs_check), (true, true));
        assert!(!shared.try_claim_inv_check(fp_local));
        let (llo, lhi) = split_fp128(fp_local);
        let resp_before = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: llo,
                fp128_hi: lhi,
            })))
            .unwrap()
            .into_inner();
        assert!(resp_before.in_visited);
        assert!(!resp_before.inv_checked);

        shared.mark_inv_checked(fp_local);
        let resp_after = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: llo,
                fp128_hi: lhi,
            })))
            .unwrap()
            .into_inner();
        assert!(resp_after.inv_checked);

        // Re-admitting an un-checked remotely ingested state claims inv check once.
        assert!(shared.try_claim_inv_check(fp));
        assert!(!shared.try_claim_inv_check(fp));
        shared.mark_inv_checked(fp);
        let (lo, hi) = split_fp128(fp);
        let resp_checked = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: lo,
                fp128_hi: hi,
            })))
            .unwrap()
            .into_inner();
        assert!(resp_checked.inv_checked);
    }

    #[test]
    fn iter9_ingest_visited_only_does_not_clobber_pre_exit_unchecked_state() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let shared = Arc::new(SharedNodeState::with_invs(
            2,
            1,
            9,
            InternTable::new(),
            0,
            true,
        ));
        let srv = ClusterRpcServer {
            shared: Arc::clone(&shared),
        };
        let fp = 11u128 << 64;
        assert!(shared.ingest_state_with_inv(
            fp,
            0,
            0,
            1,
            "Step".to_owned(),
            State(Box::new([Value::Int(101)])),
            false,
        ));
        // Duplicate post-exit visited_only must NOT clobber inv_checking/inv_checked.
        shared.ingest_visited_only(fp);
        let (lo, hi) = split_fp128(fp);
        let resp = rt
            .block_on(srv.fetch_parent(Request::new(ParentRequest {
                fp128_lo: lo,
                fp128_hi: hi,
            })))
            .unwrap()
            .into_inner();
        assert!(resp.in_visited);
        assert!(!resp.inv_checked);
        assert!(shared.try_claim_inv_check(fp));
    }

    #[test]
    fn iter9_exit_mode_drains_unchecked_buckets_and_preserves_checked_queue() {
        let shared = Arc::new(SharedNodeState::with_invs(
            2,
            1,
            9,
            InternTable::new(),
            0,
            true,
        ));
        let fp_checked = 12u128 << 64;
        let fp_unchecked = 13u128 << 64;
        assert!(shared.ingest_state_with_inv(
            fp_checked,
            0,
            0,
            1,
            "Checked".to_owned(),
            State(Box::new([Value::Int(1)])),
            true,
        ));
        assert!(shared.ingest_state_with_inv(
            fp_unchecked,
            0,
            0,
            1,
            "Unchecked".to_owned(),
            State(Box::new([Value::Int(2)])),
            false,
        ));
        // Release startup guard and mark init ready + exit requested.
        shared.pending_work.fetch_sub(1, Ordering::SeqCst);
        shared.mark_init_ready();
        shared.mark_exit_requested();

        // Unchecked state keeps active_workers > 0 until popped, checked, and requeued.
        assert_eq!(shared.snapshot().active_workers, 1);
        let item = shared
            .pop_work()
            .expect("unchecked item must drain on exit");
        assert_eq!(item.fp128, fp_unchecked);
        shared.mark_inv_checked(fp_unchecked);
        shared.requeue_unexpanded(item);
        shared.pending_work.fetch_sub(1, Ordering::SeqCst);
        assert_eq!(shared.snapshot().active_workers, 0);
        assert_eq!(shared.snapshot().queue_left, 2);

        shared.mark_finished();
        assert!(shared.pop_work().is_none());
    }

    #[test]
    fn iter9_wait_for_inv_checked_synchronizes_worker_with_admit_local_state() {
        let shared_ok = Arc::new(SharedNodeState::with_invs(
            2,
            1,
            9,
            InternTable::new(),
            0,
            true,
        ));
        let fp = 14u128 << 64;
        let st = State(Box::new([Value::Int(55)]));
        assert!(shared_ok.ingest_state(fp, 1, 0, 1, "Remote".to_owned(), st.clone()));
        let (is_new, needs_check) =
            shared_ok.admit_local_state(fp, 2, 1, 1, "Local".to_owned(), st.clone(), true);
        assert_eq!((is_new, needs_check), (false, true));
        assert!(!shared_ok.try_claim_inv_check(fp));

        let w_shared = Arc::clone(&shared_ok);
        let waiter = std::thread::spawn(move || w_shared.wait_for_inv_checked(fp));
        std::thread::sleep(Duration::from_millis(15));
        shared_ok.mark_inv_checked(fp);
        assert!(waiter.join().unwrap());

        // Abort wakes waiter with false.
        let shared_abort = Arc::new(SharedNodeState::with_invs(
            2,
            1,
            9,
            InternTable::new(),
            0,
            true,
        ));
        assert!(shared_abort.ingest_state(fp, 1, 0, 1, "Remote".to_owned(), st.clone()));
        assert_eq!(
            shared_abort.admit_local_state(fp, 2, 1, 1, "Local".to_owned(), st, true),
            (false, true)
        );
        let w_abort = Arc::clone(&shared_abort);
        let waiter_abort = std::thread::spawn(move || w_abort.wait_for_inv_checked(fp));
        std::thread::sleep(Duration::from_millis(15));
        shared_abort.mark_aborted();
        assert!(!waiter_abort.join().unwrap());
    }

    #[test]
    fn tier1_cfg_hash_and_snapshot_ctx_param_and_mod_assign() {
        let base_run_cfg = RunConfig::default();
        let cfg1 = eistla_ir::CfgFile {
            constants: vec![eistla_ir::ConstBinding::ParamAssign {
                lhs: "F".to_owned(),
                args: vec![eistla_ir::CfgValue::Int(1)],
                value: eistla_ir::CfgValue::Int(99),
                line: 1,
            }],
            ..Default::default()
        };
        let cfg2 = eistla_ir::CfgFile {
            constants: vec![eistla_ir::ConstBinding::ParamAssign {
                lhs: "F".to_owned(),
                args: vec![eistla_ir::CfgValue::Int(1)],
                value: eistla_ir::CfgValue::Int(100),
                line: 1,
            }],
            ..Default::default()
        };
        let cfg3 = eistla_ir::CfgFile {
            constants: vec![eistla_ir::ConstBinding::ModAssign {
                lhs: "C".to_owned(),
                module: "Sub".to_owned(),
                value: eistla_ir::CfgValue::Int(7),
                line: 1,
            }],
            ..Default::default()
        };
        assert_ne!(
            compute_config_hash(&base_run_cfg, &cfg1, true),
            compute_config_hash(&base_run_cfg, &cfg2, true)
        );
        assert_ne!(
            compute_config_hash(&base_run_cfg, &cfg1, true),
            compute_config_hash(&base_run_cfg, &cfg3, true)
        );

        let spec = Arc::new(CompiledSpec {
            root_module: "SnapParam".to_owned(),
            module_names: vec!["SnapParam".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![Vec::new()],
            strings: Vec::new(),
            vars: Vec::new(),
            constants: vec![eistla_ir::ConstDecl {
                id: eistla_ir::ConstId(0),
                op_id: OpId(0),
                name: "F".to_owned(),
                span: Span::default(),
            }],
            declared_atoms: Vec::new(),
            ops: vec![eistla_ir::OpDef {
                id: OpId(0),
                name: "F".to_owned(),
                module: eistla_ir::ModuleId(0),
                params: vec![eistla_ir::OpParam {
                    local: eistla_ir::LocalId(0),
                    name: "_c0".to_owned(),
                    arity: 0,
                }],
                is_recursive: false,
                level: eistla_ir::OpLevel::Constant,
                span: Span::default(),
                body: eistla_ir::OpBody::Constant(eistla_ir::ConstId(0)),
                overridable: true,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            }],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        });
        let rt_ctx = eistla_runtime::RuntimeContext::new(Arc::clone(&spec), cfg1, [], 1)
            .expect("RuntimeContext");
        let snap = SnapshotEvalContext::from_ctx(&spec, &rt_ctx);
        assert!(snap.has_const_param_values(eistla_ir::ConstId(0)));
        assert_eq!(
            snap.const_param_value(eistla_ir::ConstId(0), &[Value::Int(1)]),
            Some(&Value::Int(99))
        );
        assert_eq!(
            snap.const_param_value(eistla_ir::ConstId(0), &[Value::Int(2)]),
            None
        );
    }

    #[test]
    fn f6_iter13_cluster_fp_distinguishes_unpaired_surrogates() {
        let intern_a = InternTable::from_seeded(&["base"], &[]);
        let static_cnt = u16::try_from(intern_a.str_count()).unwrap();
        let a_hi = intern_a.intern_utf16_raw(&[0xD83D]);
        let a_lo = intern_a.intern_utf16_raw(&[0xDE00]);

        let intern_b = InternTable::from_seeded(&["base"], &[]);
        let _b_lo = intern_b.intern_utf16_raw(&[0xDE00]);
        let b_hi = intern_b.intern_utf16_raw(&[0xD83D]);
        assert_ne!(a_hi, b_hi);

        let st_hi_node_a = State(Box::new([Value::Str(a_hi)]));
        let st_lo_node_a = State(Box::new([Value::Str(a_lo)]));
        let st_hi_node_b = State(Box::new([Value::Str(b_hi)]));

        let fp_hi_a =
            fingerprint_state_by_str_text(&st_hi_node_a.0, &intern_a, static_cnt, 0).unwrap();
        let fp_lo_a =
            fingerprint_state_by_str_text(&st_lo_node_a.0, &intern_a, static_cnt, 0).unwrap();
        let fp_hi_b =
            fingerprint_state_by_str_text(&st_hi_node_b.0, &intern_b, static_cnt, 0).unwrap();

        assert_ne!(fp_hi_a, fp_lo_a);
        assert_eq!(fp_hi_a, fp_hi_b);
    }
}
