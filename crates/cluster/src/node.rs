//! Stern-Dill owner-partitioned distributed BFS model checker over `tonic` gRPC.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::net::TcpListener as StdTcpListener;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::proto::cluster_service_client::ClusterServiceClient;
use crate::proto::cluster_service_server::{ClusterService, ClusterServiceServer};
use crate::proto::{
    Empty, HandshakeRequest, HandshakeResponse, ParentRequest, ParentResponse, QuiescenceProbe,
    QuiescenceStatus, StateBatch, StateItem, StreamAck, TraceItem, ViolationKind, ViolationNotice,
};
use eistla_ir::{
    ActionPropCheck, CheckOutcome, CheckStats, EvalContext, EvalError, EvalErrorKind, HirExpr,
    InternTable, LazySet, ModuleId, OpId, PropertyChecks, RunConfig, RunMode, Span, SpecEvaluator,
    State, StrId, TraceState, Transition, Value, Violation, classify_cfg_checks,
    classify_spec_formula, eval_box_action_check, eval_constant_checks,
};
use tokio::net::TcpListener as TokioTcpListener;
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::transport::{Channel, Endpoint, Server};
use tonic::{Request, Response, Status, Streaming};

use crate::codec::{check_state_encodable, decode_state_with_intern, encode_state_with_intern};
use crate::quiescence::{ClusterTotals, NodeSnapshot, QuiescenceDecision, check_two_phase};

const NUM_SHARDS: usize = 64;
const INIT_LABEL: &str = "Initial predicate";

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

fn split_fp128(fp128: u128) -> (u64, u64) {
    let lo = u64::try_from(fp128 & u128::from(u64::MAX)).unwrap_or(0);
    let hi = u64::try_from(fp128 >> 64).unwrap_or(0);
    (lo, hi)
}

fn join_fp128(lo: u64, hi: u64) -> u128 {
    (u128::from(hi) << 64) | u128::from(lo)
}

#[derive(Clone)]
enum InitPlan {
    Op(OpId),
    Expr(HirExpr),
}

#[derive(Clone)]
enum NextPlan {
    Op(OpId),
    OrOps(Vec<OpId>),
    Expr(HirExpr),
}

struct ClusterPlan {
    init: InitPlan,
    next: NextPlan,
    checks: PropertyChecks,
    constraints: Vec<OpId>,
    action_constraints: Vec<OpId>,
    check_deadlock: bool,
    workers: usize,
    nodes: Vec<String>,
    node_id: usize,
    batch_size: usize,
}

struct ParentEntry {
    parent_fp128: u128,
    parent_node: u32,
    depth: u32,
    action_label: String,
    state: State,
}

struct PartitionShard {
    visited: HashSet<u128>,
    parents: HashMap<u128, ParentEntry>,
}

impl PartitionShard {
    fn new() -> Self {
        Self {
            visited: HashSet::new(),
            parents: HashMap::new(),
        }
    }
}

struct QueuedState {
    fp128: u128,
    depth: u32,
    state: State,
}

struct WorkQueue {
    buckets: BTreeMap<u32, VecDeque<QueuedState>>,
    len: usize,
}

impl WorkQueue {
    const fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            len: 0,
        }
    }

    fn push(&mut self, item: QueuedState) {
        self.buckets.entry(item.depth).or_default().push_back(item);
        self.len += 1;
    }

    fn pop(&mut self) -> Option<QueuedState> {
        let (&depth, _) = self.buckets.iter().next()?;
        let item = {
            let bucket = self.buckets.get_mut(&depth)?;
            bucket.pop_front()
        };
        if self.buckets.get(&depth).is_some_and(VecDeque::is_empty) {
            self.buckets.remove(&depth);
        }
        if item.is_some() {
            self.len -= 1;
        }
        item
    }
}

struct OutgoingItem {
    fp128: u128,
    parent_fp128: u128,
    parent_node: u32,
    depth: u32,
    action_label: String,
    encoded_state: Vec<u8>,
}

struct SharedNodeState {
    num_nodes: usize,
    node_id: usize,
    vocab_hash: u64,
    intern: InternTable,
    static_str_count: u16,
    shards: Vec<Mutex<PartitionShard>>,
    work_queue: Mutex<WorkQueue>,
    work_cv: Condvar,
    sent_count: AtomicU64,
    recv_count: AtomicU64,
    pending_work: AtomicU64,
    distinct_count: AtomicU64,
    generated_count: AtomicU64,
    checked_count: AtomicU64,
    max_depth: AtomicU32,
    aborted: AtomicBool,
    finished: AtomicBool,
    reporting_claimed: AtomicBool,
    violation: Mutex<Option<RecordedViolation>>,
    final_totals: Mutex<Option<ClusterTotals>>,
    fatal_error: Mutex<Option<String>>,
    shutdown_tx: watch::Sender<bool>,
}

#[derive(Clone)]
struct RecordedViolation {
    local: Option<Violation>,
    notice: ViolationNotice,
}

impl SharedNodeState {
    fn new(
        num_nodes: usize,
        node_id: usize,
        vocab_hash: u64,
        intern: InternTable,
        static_str_count: u16,
    ) -> Self {
        let mut shards = Vec::with_capacity(NUM_SHARDS);
        for _ in 0..NUM_SHARDS {
            shards.push(Mutex::new(PartitionShard::new()));
        }
        let (shutdown_tx, _) = watch::channel(false);
        Self {
            num_nodes,
            node_id,
            vocab_hash,
            intern,
            static_str_count,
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
            aborted: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            reporting_claimed: AtomicBool::new(false),
            violation: Mutex::new(None),
            final_totals: Mutex::new(None),
            fatal_error: Mutex::new(None),
            shutdown_tx,
        }
    }

    fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    fn trigger_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    fn has_recorded_violation(&self) -> bool {
        self.violation
            .lock()
            .expect("violation lock poisoned")
            .is_some()
    }

    fn is_stopped(&self) -> bool {
        self.aborted.load(Ordering::SeqCst) || self.finished.load(Ordering::SeqCst)
    }

    fn wake_workers(&self) {
        let _guard = self.work_queue.lock().expect("work_queue lock poisoned");
        self.work_cv.notify_all();
    }

    fn mark_aborted(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        self.wake_workers();
    }

    fn mark_finished(&self) {
        self.finished.store(true, Ordering::SeqCst);
        self.wake_workers();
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

    fn set_fatal_error(&self, msg: String) {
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

    fn snapshot(&self) -> NodeSnapshot {
        NodeSnapshot {
            node_id: self.node_id,
            sent_count: self.sent_count.load(Ordering::SeqCst),
            recv_count: self.recv_count.load(Ordering::SeqCst),
            active_workers: self.pending_work.load(Ordering::SeqCst),
            distinct_count: self.distinct_count.load(Ordering::SeqCst),
            generated_count: self.generated_count.load(Ordering::SeqCst),
            max_depth: self.max_depth.load(Ordering::SeqCst),
            aborted: self.aborted.load(Ordering::SeqCst),
            checked_count: self.checked_count.load(Ordering::SeqCst),
        }
    }

    fn ingest_state(
        &self,
        fp128: u128,
        parent_fp128: u128,
        parent_node: u32,
        depth: u32,
        action_label: String,
        state: State,
    ) {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let is_new = {
            let mut shard = self.shards[shard_idx].lock().expect("shard lock poisoned");
            if shard.visited.insert(fp128) {
                shard.parents.insert(
                    fp128,
                    ParentEntry {
                        parent_fp128,
                        parent_node,
                        depth,
                        action_label,
                        state: state.clone(),
                    },
                );
                true
            } else {
                // Only shorten parent chain when the exact un-permuted state matches,
                // preserving trace validity under SYMMETRY.
                if let Some(existing) = shard.parents.get_mut(&fp128)
                    && depth < existing.depth
                    && existing.state == state
                {
                    existing.parent_fp128 = parent_fp128;
                    existing.parent_node = parent_node;
                    existing.depth = depth;
                    existing.action_label = action_label;
                }
                false
            }
        };
        if is_new {
            self.max_depth.fetch_max(depth, Ordering::SeqCst);
            self.distinct_count.fetch_add(1, Ordering::SeqCst);
            self.pending_work.fetch_add(1, Ordering::SeqCst);
            {
                let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
                q.push(QueuedState {
                    fp128,
                    depth,
                    state,
                });
            }
            self.work_cv.notify_one();
        }
    }

    fn lookup_parent(&self, fp128: u128) -> Option<(u128, u32, String, State)> {
        let shard_idx = usize::try_from((fp128 >> 64) & 63).unwrap_or(0);
        let shard = self.shards[shard_idx].lock().expect("shard lock poisoned");
        shard.parents.get(&fp128).map(|entry| {
            (
                entry.parent_fp128,
                entry.parent_node,
                entry.action_label.clone(),
                entry.state.clone(),
            )
        })
    }

    fn pop_work(&self) -> Option<QueuedState> {
        let mut q = self.work_queue.lock().expect("work_queue lock poisoned");
        loop {
            if self.is_stopped() {
                return None;
            }
            if let Some(item) = q.pop() {
                return Some(item);
            }
            q = self.work_cv.wait(q).expect("work_cv wait poisoned");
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
        }
    }
}

struct ClusterRpcServer {
    shared: Arc<SharedNodeState>,
}

async fn wait_for_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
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
}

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
        let mut stream = request.into_inner();
        let mut shutdown_rx = self.shared.subscribe_shutdown();
        let mut batches_acked = 0u64;
        let mut states_acked = 0u64;

        loop {
            let batch = tokio::select! {
                biased;
                () = wait_for_shutdown(&mut shutdown_rx) => break,
                msg = stream.message() => match msg? {
                    Some(batch) => batch,
                    None => break,
                },
            };
            if self.shared.is_stopped() {
                break;
            }
            let item_count = u64::try_from(batch.items.len()).unwrap_or(u64::MAX);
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
                let state = match decode_state_with_intern(&item.encoded_state, &self.shared.intern)
                {
                    Ok(s) => s,
                    Err(e) => {
                        self.shared.pending_work.fetch_sub(1, Ordering::SeqCst);
                        return Err(Status::invalid_argument(format!(
                            "Failed to decode incoming state: {e}"
                        )));
                    }
                };
                let parent_fp128 = join_fp128(item.parent_fp128_lo, item.parent_fp128_hi);
                self.shared.ingest_state(
                    fp128,
                    parent_fp128,
                    item.parent_node,
                    item.depth,
                    item.action_label,
                    state,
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
                });
            }
            self.shared.mark_finished();
            self.trigger_async_shutdown();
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
        let Some((parent_fp128, parent_node, action_label, state)) =
            self.shared.lookup_parent(fp128)
        else {
            return Ok(Response::new(ParentResponse {
                found: false,
                ..ParentResponse::default()
            }));
        };
        let encoded_state =
            encode_state_with_intern(&state, &self.shared.intern, self.shared.static_str_count)
                .map_err(|e| Status::internal(e.message()))?;
        let (parent_fp128_lo, parent_fp128_hi) = split_fp128(parent_fp128);
        Ok(Response::new(ParentResponse {
            found: true,
            parent_fp128_lo,
            parent_fp128_hi,
            parent_node,
            action_label,
            encoded_state,
        }))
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

/// Runs the distributed checker using a pre-bound [`std::net::TcpListener`].
///
/// This eliminates TOCTOU ephemeral-port races in multi-node loopback tests.
pub fn run_cluster_with_listener(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    if let Err(err) = listener.set_nonblocking(true) {
        return CheckOutcome::ConfigError(format!(
            "Failed to configure listener nonblocking: {err}"
        ));
    }
    let plan = match build_cluster_plan(eval, ctx, cfg) {
        Ok(p) => p,
        Err(msg) => return CheckOutcome::ConfigError(msg),
    };

    if let Some(outcome) = eval_constant_checks(eval, ctx, &plan.checks, 0) {
        return outcome;
    }

    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| {
            s.spawn(|| run_with_runtime(&plan, eval, ctx, listener, opts))
                .join()
                .unwrap_or_else(|_| {
                    CheckOutcome::ConfigError("Cluster runtime thread panicked".to_owned())
                })
        })
    } else {
        run_with_runtime(&plan, eval, ctx, listener, opts)
    }
}

fn spawn_cluster_server(
    rt: &tokio::runtime::Runtime,
    shared: &Arc<SharedNodeState>,
    tokio_listener: TokioTcpListener,
) -> tokio::task::JoinHandle<Result<(), tonic::transport::Error>> {
    let server_shared = Arc::clone(shared);
    let mut server_shutdown_rx = server_shared.subscribe_shutdown();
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

fn run_with_runtime(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    listener: StdTcpListener,
    opts: ClusterRunOptions,
) -> CheckOutcome {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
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
    let shared = Arc::new(SharedNodeState::new(
        plan.nodes.len(),
        plan.node_id,
        vocab_hash,
        intern,
        static_str_count,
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
            shared.mark_aborted();
            shared.trigger_shutdown();
            let _ = rt.block_on(server_task);
            if shared.has_recorded_violation() {
                return finalize_outcome(&shared, &[], rt.handle(), started);
            }
            return CheckOutcome::ConfigError(err_msg);
        }
    };

    let (outbound_txs, writer_tasks) =
        spawn_peer_writers(&rt, plan, &peer_clients, &shared, opts.batch_delay);

    let quiescence_task = (plan.node_id == 0).then(|| {
        let (q_shared, q_clients, poll_interval) = (
            Arc::clone(&shared),
            peer_clients.clone(),
            opts.quiescence_poll_interval,
        );
        rt.spawn(async move {
            coordinator_quiescence_loop(q_shared, q_clients, poll_interval).await;
        })
    });

    if plan.node_id == 0 {
        seed_coordinator_init(
            plan,
            eval,
            ctx,
            &shared,
            &outbound_txs,
            &peer_clients,
            rt.handle(),
        );
    }
    // Release startup guard once handshakes (and node 0 Init seeding) have finished.
    shared.pending_work.fetch_sub(1, Ordering::SeqCst);

    let rt_handle = rt.handle();
    std::thread::scope(|scope| {
        for _ in 0..plan.workers {
            let w_shared = Arc::clone(&shared);
            let w_txs = &outbound_txs;
            let w_clients = &peer_clients;
            scope.spawn(move || {
                worker_loop(plan, eval, ctx, &w_shared, w_txs, w_clients, rt_handle);
            });
        }
    });

    if let Some(q_task) = quiescence_task {
        let _ = rt.block_on(q_task);
    }
    maybe_broadcast_fatal_error(plan.node_id, &shared, &peer_clients, rt.handle());
    drop(outbound_txs);
    for wt in writer_tasks {
        let _ = rt.block_on(wt);
    }
    shared.trigger_shutdown();
    let _ = rt.block_on(server_task);

    finalize_outcome(&shared, &peer_clients, rt.handle(), started)
}

fn build_cluster_plan(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
) -> Result<ClusterPlan, String> {
    if !matches!(cfg.mode, RunMode::Check) {
        return Err("Distributed cluster mode only supports RunMode::Check".to_owned());
    }
    let Some(cluster_cfg) = cfg.cluster.as_ref() else {
        return Err("Missing cluster configuration".to_owned());
    };
    if cluster_cfg.nodes.is_empty() || cluster_cfg.node_id >= cluster_cfg.nodes.len() {
        return Err("Invalid cluster nodes or node_id".to_owned());
    }

    let spec = eval.spec();
    let cfg_file = ctx.cfg();
    if cfg_file.alias.is_some() {
        return Err("ALIAS directive is not supported".to_owned());
    }
    if cfg_file.view.is_some() {
        return Err("Distributed cluster mode does not support VIEW".to_owned());
    }
    if cfg_file.postcondition.is_some() {
        return Err("Distributed cluster mode does not support POSTCONDITION".to_owned());
    }

    let checks = classify_cfg_checks(spec, cfg_file, &|id| ctx.resolve_op(id))?;
    if !checks.liveness.is_empty() {
        let names: Vec<String> = checks.liveness.iter().map(|(n, _)| n.clone()).collect();
        return Err(format!(
            "Distributed cluster mode does not support temporal liveness properties: {}",
            names.join(", ")
        ));
    }

    let (init, next) = resolve_init_next(spec, ctx)?;
    let constraints = resolve_zero_ary_ops(spec, ctx, &cfg_file.constraints, "CONSTRAINT")?;
    let action_constraints =
        resolve_zero_ary_ops(spec, ctx, &cfg_file.action_constraints, "ACTION_CONSTRAINT")?;

    Ok(ClusterPlan {
        init,
        next,
        checks,
        constraints,
        action_constraints,
        check_deadlock: cfg.check_deadlock && cfg_file.check_deadlock.unwrap_or(true),
        workers: cfg.workers.max(1),
        nodes: cluster_cfg.nodes.clone(),
        node_id: cluster_cfg.node_id,
        batch_size: cluster_cfg.batch_size.max(1),
    })
}

fn resolve_zero_ary_ops(
    spec: &eistla_ir::CompiledSpec,
    ctx: &dyn EvalContext,
    names: &[String],
    kind: &str,
) -> Result<Vec<OpId>, String> {
    let mut ops = Vec::with_capacity(names.len());
    for name in names {
        let Some(def) = spec.find_op(name) else {
            return Err(format!("{kind} {name} not found in specification"));
        };
        if !def.params.is_empty() {
            return Err(format!("{kind} {name} must take zero arguments"));
        }
        ops.push(ctx.resolve_op(def.id));
    }
    Ok(ops)
}

fn effective_expr_level(
    spec: &eistla_ir::CompiledSpec,
    ctx: &dyn EvalContext,
    expr: &HirExpr,
) -> eistla_ir::OpLevel {
    let mut lvl = eistla_ir::expr_level(spec, &|id| ctx.resolve_op(id), expr);
    if let HirExpr::OpCall { op, args, .. } = expr
        && args.is_empty()
    {
        let resolved = ctx.resolve_op(*op);
        lvl = lvl.max(spec.op(resolved).level);
    }
    lvl
}

fn resolve_init_next(
    spec: &eistla_ir::CompiledSpec,
    ctx: &dyn EvalContext,
) -> Result<(InitPlan, NextPlan), String> {
    let cfg_file = ctx.cfg();
    if let Some(spec_name) = &cfg_file.specification {
        if cfg_file.init.is_some() || cfg_file.next.is_some() {
            return Err("SPECIFICATION cannot be combined with INIT or NEXT".to_owned());
        }
        let Some(spec_def) = spec.find_op(spec_name) else {
            return Err(format!(
                "SPECIFICATION {spec_name} not found in specification"
            ));
        };
        if !spec_def.params.is_empty() {
            return Err(format!(
                "SPECIFICATION {spec_name} must take zero arguments"
            ));
        }
        let spec_op = ctx.resolve_op(spec_def.id);
        let decomp = classify_spec_formula(spec, spec_op, &|id| ctx.resolve_op(id))?;
        if effective_expr_level(spec, ctx, &decomp.init) == eistla_ir::OpLevel::Constant {
            return Err("The initial predicate cannot be a constant".to_owned());
        }
        let init = extract_init_plan(ctx, &decomp.init);
        let next = extract_next_plan(ctx, &decomp.next);
        return Ok((init, next));
    }

    let init_name = cfg_file
        .init
        .as_deref()
        .ok_or_else(|| "Missing INIT or SPECIFICATION".to_owned())?;
    let next_name = cfg_file
        .next
        .as_deref()
        .ok_or_else(|| "Missing NEXT or SPECIFICATION".to_owned())?;

    let init_ops = resolve_zero_ary_ops(spec, ctx, &[init_name.to_owned()], "INIT")?;
    let init_check_expr = HirExpr::OpCall {
        op: init_ops[0],
        args: Vec::new(),
        span: spec.op(init_ops[0]).span,
    };
    if effective_expr_level(spec, ctx, &init_check_expr) == eistla_ir::OpLevel::Constant {
        return Err(format!(
            "The initial predicate {init_name} cannot be a constant"
        ));
    }
    let next_ops = resolve_zero_ary_ops(spec, ctx, &[next_name.to_owned()], "NEXT")?;
    let next_check_expr = HirExpr::OpCall {
        op: next_ops[0],
        args: Vec::new(),
        span: spec.op(next_ops[0]).span,
    };
    if effective_expr_level(spec, ctx, &next_check_expr) == eistla_ir::OpLevel::Constant {
        return Err(format!(
            "The next-state relation {next_name} cannot be a constant"
        ));
    }
    Ok((InitPlan::Op(init_ops[0]), NextPlan::Op(next_ops[0])))
}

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

fn strip_scheme(addr: &str) -> &str {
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

async fn handshake_all_peers(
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
        let p_shared = Arc::clone(shared);
        handles.spawn(async move {
            connect_and_handshake(
                peer_id,
                endpoint_str,
                num_nodes_u32,
                self_id_u32,
                vocab_hash,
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

async fn connect_and_handshake(
    peer_id: usize,
    endpoint_str: String,
    num_nodes_u32: u32,
    self_id_u32: u32,
    vocab_hash: u64,
    timeout: Duration,
    shared: Arc<SharedNodeState>,
) -> Result<(usize, ClusterServiceClient<Channel>), String> {
    let endpoint = Endpoint::from_shared(endpoint_str.clone())
        .map_err(|e| format!("Invalid peer URL {endpoint_str}: {e}"))?;
    let deadline = Instant::now() + timeout;
    let mut backoff = Duration::from_millis(10);
    let peer_u32 = u32::try_from(peer_id).unwrap_or(u32::MAX);

    loop {
        if shared.is_stopped() {
            return Err("Cluster aborted during handshake".to_owned());
        }
        if let Ok(channel) = endpoint.connect().await {
            let mut client = ClusterServiceClient::new(channel);
            let req = HandshakeRequest {
                num_nodes: num_nodes_u32,
                node_id: self_id_u32,
                vocab_hash,
                expected_node_id: peer_u32,
            };
            if let Ok(resp) = client.handshake(req).await {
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
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "Timed out waiting for handshake with peer {peer_id} ({endpoint_str})"
            ));
        }
        let sleep_for = backoff.min(deadline.saturating_duration_since(now));
        tokio::time::sleep(sleep_for).await;
        backoff = (backoff * 2).min(Duration::from_millis(100));
    }
}

type OutboundSenderVec = Vec<Option<mpsc::Sender<OutgoingItem>>>;

fn spawn_peer_writers(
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

async fn peer_writer_loop(
    peer_id: usize,
    sender_node: u32,
    batch_size: usize,
    batch_delay: Duration,
    mut client: ClusterServiceClient<Channel>,
    mut rx: mpsc::Receiver<OutgoingItem>,
    shared: Arc<SharedNodeState>,
) {
    let (batch_tx, batch_rx) = mpsc::channel::<StateBatch>(16);
    let mut stream_fut = tokio::spawn(async move {
        client
            .stream_states(Request::new(ReceiverStream::new(batch_rx)))
            .await
    });
    let mut shutdown_rx = shared.subscribe_shutdown();
    let mut stream_result = None;

    let mut batch_seq = 0u64;
    loop {
        let first = tokio::select! {
            res = &mut stream_fut => {
                stream_result = Some(res);
                break;
            }
            () = wait_for_shutdown(&mut shutdown_rx) => break,
            item = rx.recv() => match item {
                Some(v) => v,
                None => break,
            },
        };
        if shared.is_stopped() {
            break;
        }
        let mut items = Vec::with_capacity(batch_size);
        items.push(to_proto_state_item(first));
        while items.len() < batch_size {
            match rx.try_recv() {
                Ok(next_item) => items.push(to_proto_state_item(next_item)),
                Err(_) => break,
            }
        }
        if !batch_delay.is_zero() {
            tokio::select! {
                res = &mut stream_fut => {
                    stream_result = Some(res);
                    break;
                }
                () = wait_for_shutdown(&mut shutdown_rx) => break,
                () = tokio::time::sleep(batch_delay) => {}
            }
            if shared.is_stopped() {
                break;
            }
        }
        batch_seq += 1;
        let batch = StateBatch {
            sender_node,
            batch_seq,
            items,
        };
        tokio::select! {
            res = &mut stream_fut => {
                stream_result = Some(res);
                break;
            }
            () = wait_for_shutdown(&mut shutdown_rx) => break,
            send_res = batch_tx.send(batch) => {
                if send_res.is_err() {
                    break;
                }
            }
        }
    }

    drop(batch_tx);
    drop(rx);
    await_peer_writer_stream(
        peer_id,
        stream_result,
        stream_fut,
        &mut shutdown_rx,
        &shared,
    )
    .await;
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
        if let Ok(res) = tokio::time::timeout(Duration::from_secs(2), &mut stream_fut).await {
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
    StateItem {
        fp128_lo,
        fp128_hi,
        parent_fp128_lo,
        parent_fp128_hi,
        parent_node: item.parent_node,
        depth: item.depth,
        action_label: item.action_label,
        encoded_state: item.encoded_state,
    }
}

async fn coordinator_quiescence_loop(
    shared: Arc<SharedNodeState>,
    peer_clients: Vec<Option<ClusterServiceClient<Channel>>>,
    poll_interval: Duration,
) {
    let mut epoch = 0u64;
    let mut shutdown_rx = shared.subscribe_shutdown();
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
                shared.trigger_shutdown();
                return;
            }
            QuiescenceDecision::NotReady => {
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
        });
    }
    Ok(snapshots)
}

fn check_assumes(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) -> bool {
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

fn seed_coordinator_init(
    plan: &ClusterPlan,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
) {
    if !check_assumes(eval, ctx, shared, peer_clients, rt_handle) {
        return;
    }

    let init_states = match eval_init_plan(eval, ctx, &plan.init) {
        Ok(states) => states,
        Err(err) => {
            let v = eval_error_to_violation(&err, 75, 75, true, Vec::new());
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
            return;
        }
    };

    let mut seen_init = HashSet::new();
    for s0 in init_states {
        if shared.is_stopped() {
            return;
        }
        shared.generated_count.fetch_add(1, Ordering::SeqCst);
        let init_trace = vec![TraceState {
            action_label: INIT_LABEL.to_owned(),
            state: s0.clone(),
        }];
        if let Some(violation) = check_init_properties(eval, ctx, &plan.checks, &s0, &init_trace) {
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &violation);
            return;
        }
        match eval_state_constraints(eval, ctx, &plan.constraints, &s0) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(err) => {
                let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
        }

        let s0_enc = encode_state_with_intern(&s0, &shared.intern, shared.static_str_count);
        let fp128 = match cluster_canonical_fp128(ctx, &s0, shared.static_str_count) {
            Ok(fp) => fp,
            Err(err) => {
                let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
        };
        if !seen_init.insert(fp128) {
            continue;
        }

        let owner = owner_for_fp(fp128, plan.nodes.len());
        if owner == 0 {
            if plan.nodes.len() > 1
                && let Err(err) = s0_enc
            {
                let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                return;
            }
            shared.ingest_state(fp128, 0, u32::MAX, 0, INIT_LABEL.to_owned(), s0);
        } else {
            let encoded_state = match s0_enc {
                Ok(b) => b,
                Err(err) => {
                    let v = eval_error_to_violation(&err, 75, 75, true, init_trace);
                    claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
                    return;
                }
            };
            route_remote_state(
                shared,
                outbound_txs,
                owner,
                OutgoingItem {
                    fp128,
                    parent_fp128: 0,
                    parent_node: u32::MAX,
                    depth: 0,
                    action_label: INIT_LABEL.to_owned(),
                    encoded_state,
                },
            );
        }
    }
}

fn eval_init_plan(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    init: &InitPlan,
) -> eistla_ir::EvalResult<Vec<State>> {
    match init {
        InitPlan::Op(op) => eval.generate_init(ctx, *op),
        InitPlan::Expr(expr) => eval.generate_init_expr(ctx, expr),
    }
}

fn eval_next_plan(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    next: &NextPlan,
    state: &State,
) -> eistla_ir::EvalResult<Vec<Transition>> {
    match next {
        NextPlan::Op(op) => eval.generate_next(ctx, *op, state),
        NextPlan::OrOps(ops) => {
            let mut all = Vec::new();
            for &op in ops {
                all.extend(eval.generate_next(ctx, op, state)?);
            }
            Ok(all)
        }
        NextPlan::Expr(expr) => eval.generate_next_expr(ctx, expr, state),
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

fn eval_state_constraints(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    constraints: &[OpId],
    state: &State,
) -> eistla_ir::EvalResult<bool> {
    for &op in constraints {
        if !eval_bool_op(eval, ctx, op, state, None, "CONSTRAINT")? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn eval_action_constraints(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    action_constraints: &[OpId],
    state: &State,
    next_state: &State,
) -> eistla_ir::EvalResult<bool> {
    for &op in action_constraints {
        if !eval_bool_op(eval, ctx, op, state, Some(next_state), "ACTION_CONSTRAINT")? {
            return Ok(false);
        }
    }
    Ok(true)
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
                return Some(eval_error_to_violation(
                    &err,
                    77,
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
    while let Some(item) = shared.pop_work() {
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
        if !ok {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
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
    let QueuedState {
        fp128,
        depth,
        state,
    } = item;

    // Node 0 already checked depth-0 Init states before routing them.
    if depth > 0
        && let Some(violation) = check_state_on_worker(
            eval,
            ctx,
            &plan.checks,
            shared,
            peer_clients,
            rt_handle,
            fp128,
            depth,
            &state,
        )
    {
        claim_and_broadcast_violation(shared, peer_clients, rt_handle, &violation);
        return false;
    }

    let transitions = match eval_next_plan(eval, ctx, &plan.next, &state) {
        Ok(ts) => ts,
        Err(err) => {
            if let Some(trace) =
                reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
            {
                let v = eval_error_to_violation(&err, 75, 14, false, trace);
                claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
            }
            return false;
        }
    };

    if transitions.is_empty() && plan.check_deadlock {
        if let Some(trace) =
            reconstruct_trace_sync(shared, peer_clients, rt_handle, fp128, plan.node_id)
        {
            let v = Violation::Deadlock { trace };
            claim_and_broadcast_violation(shared, peer_clients, rt_handle, &v);
        }
        return false;
    }

    for tr in transitions {
        if shared.is_stopped()
            || !process_transition(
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
            )
        {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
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
) -> bool {
    let label = format_action_label(
        tr.action_name.as_deref(),
        tr.span,
        &eval.spec().module_names,
    );

    if !plan.checks.action_props.is_empty()
        && let Some(quick) =
            check_action_props(eval, ctx, &plan.checks.action_props, state, &tr.state, &[])
    {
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
        return false;
    }

    let has_constraints = !plan.action_constraints.is_empty() || !plan.constraints.is_empty();
    if has_constraints {
        if let Some(quick) = check_state_invariants(
            eval,
            ctx,
            &plan.checks,
            &tr.state,
            parent_depth.saturating_add(1),
            &[],
        ) {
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
            return false;
        }
        match eval_action_constraints(eval, ctx, &plan.action_constraints, state, &tr.state) {
            Ok(true) => {}
            Ok(false) => {
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                return true;
            }
            Err(err) => {
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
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
                return false;
            }
        }
        match eval_state_constraints(eval, ctx, &plan.constraints, &tr.state) {
            Ok(true) => {}
            Ok(false) => {
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
                return true;
            }
            Err(err) => {
                shared.generated_count.fetch_add(1, Ordering::SeqCst);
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
                return false;
            }
        }
    }

    dispatch_successor(
        plan,
        eval,
        ctx,
        shared,
        outbound_txs,
        peer_clients,
        rt_handle,
        parent_fp128,
        parent_depth,
        label,
        tr.state,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_successor(
    plan: &ClusterPlan,
    _eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    shared: &Arc<SharedNodeState>,
    outbound_txs: &OutboundSenderVec,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    parent_fp128: u128,
    parent_depth: u32,
    label: String,
    next_state: State,
) -> bool {
    shared.generated_count.fetch_add(1, Ordering::SeqCst);
    let next_fp = match cluster_canonical_fp128(ctx, &next_state, shared.static_str_count) {
        Ok(fp) => fp,
        Err(err) => {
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
            return false;
        }
    };

    let owner = owner_for_fp(next_fp, plan.nodes.len());
    let next_depth = parent_depth.saturating_add(1);
    let self_node_u32 = u32::try_from(plan.node_id).unwrap_or(u32::MAX);
    if owner == plan.node_id {
        if plan.nodes.len() > 1
            && let Err(err) = check_state_encodable(&next_state)
        {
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
            return false;
        }
        shared.ingest_state(
            next_fp,
            parent_fp128,
            self_node_u32,
            next_depth,
            label,
            next_state,
        );
        return true;
    }

    let encoded_state =
        match encode_state_with_intern(&next_state, &shared.intern, shared.static_str_count) {
            Ok(bytes) => bytes,
            Err(err) => {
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
                return false;
            }
        };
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
        },
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn report_transition_error(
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
fn report_lazy_transition_violation(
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

fn route_remote_state(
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

fn eval_error_to_violation(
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
        EvalErrorKind::UnsupportedTemporal { .. } => Violation::EvalFailure {
            exit_code: 255,
            message: err.message(),
            trace: Vec::new(),
        },
        _ => Violation::EvalFailure {
            exit_code: eval_exit,
            message: err.message(),
            trace,
        },
    }
}

fn reconstruct_trace_sync(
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
            let st = decode_state_with_intern(&resp.encoded_state, &shared.intern)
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

fn claim_and_broadcast_violation(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    violation: &Violation,
) {
    if shared
        .reporting_claimed
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let notice = violation_to_notice(
        shared.node_id,
        violation,
        &shared.intern,
        shared.static_str_count,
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
        rt_handle.block_on(broadcast_notice_async(shared, peer_clients, notice, None));
    }
    shared.mark_aborted();
    shared.trigger_shutdown();
}

async fn broadcast_notice_async(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    notice: ViolationNotice,
    per_peer_timeout: Option<Duration>,
) {
    let mut joins = tokio::task::JoinSet::new();
    for (idx, client_opt) in peer_clients.iter().enumerate() {
        if idx == shared.node_id {
            continue;
        }
        let Some(mut client) = client_opt.clone() else {
            continue;
        };
        let n = notice.clone();
        joins.spawn(async move {
            match per_peer_timeout {
                Some(dur) => {
                    let _ = tokio::time::timeout(dur, client.report_violation(n)).await;
                }
                None => {
                    let _ = client.report_violation(n).await;
                }
            }
        });
    }
    while joins.join_next().await.is_some() {}
}

fn maybe_broadcast_fatal_error(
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
    intern: &InternTable,
    static_str_count: u16,
) -> ViolationNotice {
    let origin = u32::try_from(origin_node).unwrap_or(u32::MAX);
    let mut notice = ViolationNotice {
        origin_node: origin,
        anchor_node: u32::MAX,
        ..ViolationNotice::default()
    };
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
            notice.tail = encode_trace_items(trace, intern, static_str_count);
        }
        Violation::Invariant {
            name,
            in_init,
            trace,
        } => {
            notice.kind = ViolationKind::Invariant as i32;
            notice.name_or_label.clone_from(name);
            notice.in_init = *in_init;
            notice.tail = encode_trace_items(trace, intern, static_str_count);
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
            notice.tail = encode_trace_items(trace, intern, static_str_count);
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
            notice.tail = encode_trace_items(trace, intern, static_str_count);
        }
        Violation::EvalFailure {
            exit_code,
            message,
            trace,
        } => {
            notice.kind = ViolationKind::EvalFailure as i32;
            notice.exit_code = *exit_code;
            notice.message.clone_from(message);
            notice.tail = encode_trace_items(trace, intern, static_str_count);
        }
        Violation::Temporal { names, trace, .. } => {
            notice.kind = ViolationKind::EvalFailure as i32;
            notice.message = format!("Unexpected temporal violation: {}", names.join(", "));
            notice.tail = encode_trace_items(trace, intern, static_str_count);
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
    intern: &InternTable,
    static_str_count: u16,
) -> Vec<TraceItem> {
    let mut out = Vec::with_capacity(trace.len());
    for step in trace {
        let Ok(encoded_state) = encode_state_with_intern(&step.state, intern, static_str_count)
        else {
            // Unencodable states (e.g. containing infinite LazySets like Nat) cannot
            // be sent over gRPC, while origin_node preserves the full local trace.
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
    intern: &InternTable,
) -> Result<Vec<TraceState>, String> {
    let mut trace = Vec::with_capacity(items.len());
    for item in items {
        let state = decode_state_with_intern(&item.encoded_state, intern)
            .map_err(|e| format!("Failed to decode trace item state: {e}"))?;
        trace.push(TraceState {
            action_label: item.action_label.clone(),
            state,
        });
    }
    Ok(trace)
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
        rt_handle.block_on(reconstruct_trace_async(
            shared,
            peer_clients,
            anchor_fp,
            notice.anchor_node,
        ))?
    };
    let tail = decode_trace_items(&notice.tail, &shared.intern)?;
    trace.extend(tail);

    let span = extract_span_from_notice(&notice);
    let kind = ViolationKind::try_from(notice.kind).unwrap_or(ViolationKind::Unspecified);
    Ok(match kind {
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
        ViolationKind::EvalFailure | ViolationKind::Unspecified => Violation::EvalFailure {
            exit_code: notice.exit_code,
            message: notice.message,
            trace,
        },
    })
}

fn finalize_outcome(
    shared: &Arc<SharedNodeState>,
    peer_clients: &[Option<ClusterServiceClient<Channel>>],
    rt_handle: &tokio::runtime::Handle,
    started: Instant,
) -> CheckOutcome {
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let recorded_opt = shared
        .violation
        .lock()
        .expect("violation lock poisoned")
        .clone();
    if let Some(recorded) = recorded_opt {
        if let Some(local_v) = recorded.local {
            return CheckOutcome::Violated(local_v, shared.local_stats(duration_ms));
        }
        return match decode_violation_notice(shared, peer_clients, rt_handle, recorded.notice) {
            Ok(violation) => CheckOutcome::Violated(violation, shared.local_stats(duration_ms)),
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

    let totals = shared
        .final_totals
        .lock()
        .expect("final_totals lock poisoned")
        .unwrap_or_else(|| ClusterTotals {
            total_sent: 0,
            total_recv: 0,
            distinct_count: shared.distinct_count.load(Ordering::SeqCst),
            generated_count: shared.generated_count.load(Ordering::SeqCst),
            max_depth: shared.max_depth.load(Ordering::SeqCst),
            checked_count: shared.checked_count.load(Ordering::SeqCst),
        });

    CheckOutcome::Success(CheckStats {
        states_generated: totals.generated_count,
        distinct_states: totals.distinct_count,
        queue_left: 0,
        max_depth: usize::try_from(totals.max_depth).unwrap_or(usize::MAX),
        states_checked: totals.checked_count,
        duration_ms,
    })
}

fn state_has_dynamic_str(state: &State, static_str_count: u16) -> bool {
    state
        .0
        .iter()
        .any(|v| value_has_dynamic_str(v, static_str_count))
}

fn value_has_dynamic_str(val: &Value, static_str_count: u16) -> bool {
    match val {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => false,
        Value::Str(s) => s.0 >= static_str_count,
        Value::Set(items) | Value::Seq(items) => items
            .iter()
            .any(|v| value_has_dynamic_str(v, static_str_count)),
        Value::Record(fields) => fields
            .iter()
            .any(|(k, v)| k.0 >= static_str_count || value_has_dynamic_str(v, static_str_count)),
        Value::AtomFunc(entries) => entries
            .iter()
            .any(|(_, v)| value_has_dynamic_str(v, static_str_count)),
        Value::Func(entries) => entries.iter().any(|(k, v)| {
            value_has_dynamic_str(k, static_str_count) || value_has_dynamic_str(v, static_str_count)
        }),
        Value::LazySet(lazy) => lazy_has_dynamic_str(lazy, static_str_count),
    }
}

fn lazy_has_dynamic_str(lazy: &LazySet, static_str_count: u16) -> bool {
    match lazy {
        LazySet::Builtin(_) | LazySet::Seq(_) => false,
        LazySet::FuncSet { domain, codomain } => {
            value_has_dynamic_str(domain, static_str_count)
                || value_has_dynamic_str(codomain, static_str_count)
        }
        LazySet::RecordSet(fields) => fields
            .iter()
            .any(|(k, v)| k.0 >= static_str_count || value_has_dynamic_str(v, static_str_count)),
        LazySet::Subset(s) => value_has_dynamic_str(s, static_str_count),
        LazySet::Union(parts) | LazySet::Intersect(parts) | LazySet::Cross(parts) => parts
            .iter()
            .any(|v| value_has_dynamic_str(v, static_str_count)),
        LazySet::Diff(lhs, rhs) => {
            value_has_dynamic_str(lhs, static_str_count)
                || value_has_dynamic_str(rhs, static_str_count)
        }
    }
}

fn value_has_lazy_set(val: &Value) -> bool {
    match val {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Str(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => false,
        Value::LazySet(_) => true,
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
        | Value::Str(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => Ok(val.clone()),
        Value::LazySet(_) => {
            let canonical = val.to_canonical()?;
            canonicalize_value_lazy_sets(&canonical)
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

fn canonicalize_state_lazy_sets(state: &State) -> eistla_ir::EvalResult<Cow<'_, State>> {
    if !state.0.iter().any(value_has_lazy_set) {
        return Ok(Cow::Borrowed(state));
    }
    let mut out = Vec::with_capacity(state.0.len());
    for v in &state.0 {
        out.push(canonicalize_value_lazy_sets(v)?);
    }
    Ok(Cow::Owned(State(out.into_boxed_slice())))
}

fn cluster_canonical_fp128(
    ctx: &dyn EvalContext,
    state: &State,
    static_str_count: u16,
) -> eistla_ir::EvalResult<u128> {
    let state = canonicalize_state_lazy_sets(state)?;
    if !state_has_dynamic_str(&state, static_str_count) {
        return ctx.canonical_fp128(&state);
    }
    let intern = ctx.intern();
    let mut best: Vec<Value> = state.0.to_vec();
    for perm in ctx.symmetry_perms() {
        let permuted: Vec<Value> = state.0.iter().map(|v| v.permute(perm)).collect();
        if cmp_value_slice_by_text(&permuted, &best, intern, static_str_count)
            == std::cmp::Ordering::Less
        {
            best = permuted;
        }
    }
    fingerprint_state_by_str_text(&best, intern, static_str_count)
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
        (true, true) => intern.get_str(a).cmp(&intern.get_str(b)),
    }
}

fn value_rank(v: &Value) -> u8 {
    match v {
        Value::Bool(_) => 0,
        Value::Int(_) => 1,
        Value::Str(_) => 2,
        Value::Atom(_) => 3,
        Value::AtomSet(_) => 4,
        Value::IntRange(_, _) => 5,
        Value::Set(_) => 6,
        Value::Seq(_) => 7,
        Value::Record(_) => 8,
        Value::AtomFunc(_) => 9,
        Value::Func(_) => 10,
        Value::LazySet(_) => 11,
    }
}

fn cmp_value_slice_by_text(
    a: &[Value],
    b: &[Value],
    intern: &InternTable,
    static_str_count: u16,
) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = cmp_value_by_str_text(x, y, intern, static_str_count);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

fn cmp_value_by_str_text(
    a: &Value,
    b: &Value,
    intern: &InternTable,
    static_str_count: u16,
) -> std::cmp::Ordering {
    let ra = value_rank(a);
    let rb = value_rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Int(x), Value::Int(y)) => x.cmp(y),
        (Value::Str(x), Value::Str(y)) => cmp_str_by_text(*x, *y, intern, static_str_count),
        (Value::Atom(x), Value::Atom(y)) => x.cmp(y),
        (Value::AtomSet(x), Value::AtomSet(y)) => x.cmp(y),
        (Value::IntRange(x0, x1), Value::IntRange(y0, y1)) => x0.cmp(y0).then_with(|| x1.cmp(y1)),
        (Value::Set(xs), Value::Set(ys)) => {
            let mut sa: Vec<&Value> = xs.iter().collect();
            let mut sb: Vec<&Value> = ys.iter().collect();
            sa.sort_by(|x, y| cmp_value_by_str_text(x, y, intern, static_str_count));
            sb.sort_by(|x, y| cmp_value_by_str_text(x, y, intern, static_str_count));
            for (x, y) in sa.iter().zip(sb.iter()) {
                let ord = cmp_value_by_str_text(x, y, intern, static_str_count);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::Seq(xs), Value::Seq(ys)) => {
            cmp_value_slice_by_text(xs, ys, intern, static_str_count)
        }
        (Value::Record(xs), Value::Record(ys)) => {
            let mut sa: Vec<(StrId, &Value)> = xs.iter().map(|(k, v)| (*k, v)).collect();
            let mut sb: Vec<(StrId, &Value)> = ys.iter().map(|(k, v)| (*k, v)).collect();
            sa.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            sb.sort_by(|x, y| cmp_str_by_text(x.0, y.0, intern, static_str_count));
            for ((kx, vx), (ky, vy)) in sa.iter().zip(sb.iter()) {
                let ord = cmp_str_by_text(*kx, *ky, intern, static_str_count)
                    .then_with(|| cmp_value_by_str_text(vx, vy, intern, static_str_count));
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::AtomFunc(xs), Value::AtomFunc(ys)) => {
            for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                let ord = kx
                    .cmp(ky)
                    .then_with(|| cmp_value_by_str_text(vx, vy, intern, static_str_count));
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            xs.len().cmp(&ys.len())
        }
        (Value::Func(xs), Value::Func(ys)) => {
            let mut sa: Vec<(&Value, &Value)> = xs.iter().map(|(k, v)| (k, v)).collect();
            let mut sb: Vec<(&Value, &Value)> = ys.iter().map(|(k, v)| (k, v)).collect();
            sa.sort_by(|x, y| cmp_value_by_str_text(x.0, y.0, intern, static_str_count));
            sb.sort_by(|x, y| cmp_value_by_str_text(x.0, y.0, intern, static_str_count));
            for ((kx, vx), (ky, vy)) in sa.iter().zip(sb.iter()) {
                let ord = cmp_value_by_str_text(kx, ky, intern, static_str_count)
                    .then_with(|| cmp_value_by_str_text(vx, vy, intern, static_str_count));
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            sa.len().cmp(&sb.len())
        }
        (Value::LazySet(x), Value::LazySet(y)) => {
            match (
                canonicalize_value_lazy_sets(a),
                canonicalize_value_lazy_sets(b),
            ) {
                (Ok(ca), Ok(cb)) => cmp_value_by_str_text(&ca, &cb, intern, static_str_count),
                _ => x.cmp(y),
            }
        }
        _ => std::cmp::Ordering::Equal,
    }
}

fn fingerprint_state_by_str_text(
    values: &[Value],
    intern: &InternTable,
    static_str_count: u16,
) -> eistla_ir::EvalResult<u128> {
    let mut h = LocalSip128::new();
    let count = u64::try_from(values.len()).unwrap_or(u64::MAX);
    h.write_bytes(&count.to_le_bytes());
    for v in values {
        feed_value_by_str_text(v, &mut h, intern, static_str_count)?;
    }
    Ok(h.finish())
}

fn feed_str_id(h: &mut LocalSip128, s: StrId, intern: &InternTable, static_str_count: u16) {
    if s.0 >= static_str_count {
        let text = intern.get_str(s);
        h.write_u8(0x13);
        let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
        h.write_bytes(&len.to_le_bytes());
        h.write_bytes(text.as_bytes());
    } else {
        h.write_u8(0x03);
        h.write_bytes(&s.0.to_le_bytes());
    }
}

fn feed_value_by_str_text(
    val: &Value,
    h: &mut LocalSip128,
    intern: &InternTable,
    static_str_count: u16,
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
        Value::Str(s) => feed_str_id(h, *s, intern, static_str_count),
        Value::Atom(a) => {
            h.write_u8(0x04);
            h.write_bytes(&a.0.to_le_bytes());
        }
        Value::AtomSet(mask) => {
            h.write_u8(0x05);
            h.write_bytes(&mask.to_le_bytes());
        }
        Value::IntRange(lo, hi) => {
            h.write_u8(0x06);
            h.write_bytes(&lo.to_le_bytes());
            h.write_bytes(&hi.to_le_bytes());
        }
        Value::Set(items) => {
            h.write_u8(0x07);
            let mut sorted: Vec<&Value> = items.iter().collect();
            sorted.sort_by(|x, y| cmp_value_by_str_text(x, y, intern, static_str_count));
            let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for item in sorted {
                feed_value_by_str_text(item, h, intern, static_str_count)?;
            }
        }
        Value::Seq(items) => {
            h.write_u8(0x08);
            let len = u64::try_from(items.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for item in items.iter() {
                feed_value_by_str_text(item, h, intern, static_str_count)?;
            }
        }
        Value::Record(fields) => {
            if fields.iter().all(|(k, _)| k.0 < static_str_count) {
                h.write_u8(0x09);
                let len = u64::try_from(fields.len()).unwrap_or(u64::MAX);
                h.write_bytes(&len.to_le_bytes());
                for (k, v) in fields.iter() {
                    h.write_bytes(&k.0.to_le_bytes());
                    feed_value_by_str_text(v, h, intern, static_str_count)?;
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
                    feed_value_by_str_text(v, h, intern, static_str_count)?;
                }
            }
        }
        Value::AtomFunc(entries) => {
            h.write_u8(0x0A);
            let len = u64::try_from(entries.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for (k, v) in entries.iter() {
                h.write_bytes(&k.0.to_le_bytes());
                feed_value_by_str_text(v, h, intern, static_str_count)?;
            }
        }
        Value::Func(entries) => {
            h.write_u8(0x0B);
            let mut sorted: Vec<(&Value, &Value)> = entries.iter().map(|(k, v)| (k, v)).collect();
            sorted.sort_by(|x, y| cmp_value_by_str_text(x.0, y.0, intern, static_str_count));
            let len = u64::try_from(sorted.len()).unwrap_or(u64::MAX);
            h.write_bytes(&len.to_le_bytes());
            for (k, v) in sorted {
                feed_value_by_str_text(k, h, intern, static_str_count)?;
                feed_value_by_str_text(v, h, intern, static_str_count)?;
            }
        }
        Value::LazySet(_) => {
            let canonical = val.to_canonical()?;
            feed_value_by_str_text(&canonical, h, intern, static_str_count)?;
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

        let hash_a = fingerprint_state_by_str_text(&st_a, &tbl_a, static_cnt).unwrap();
        let hash_b = fingerprint_state_by_str_text(&st_b, &tbl_b, static_cnt).unwrap();
        assert_eq!(hash_a, hash_b);
        assert_eq!(owner_for_fp(hash_a, 4), owner_for_fp(hash_b, 4));

        // Static-key records must hash identically to `State::fingerprint128`.
        let static_only_rec = [Value::make_record(vec![(a_static, Value::Int(7))])];
        let hash_rec_cluster =
            fingerprint_state_by_str_text(&static_only_rec, &tbl_a, static_cnt).unwrap();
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
        let fwd_zero =
            cluster_canonical_fp128(&ctx_a, &make_sym_state(a_alpha, a_beta), static_cnt).unwrap();
        let fwd_one =
            cluster_canonical_fp128(&ctx_a, &make_sym_state(a_beta, a_alpha), static_cnt).unwrap();
        let rev_zero =
            cluster_canonical_fp128(&ctx_b, &make_sym_state(b_alpha, b_beta), static_cnt).unwrap();
        let rev_one =
            cluster_canonical_fp128(&ctx_b, &make_sym_state(b_beta, b_alpha), static_cnt).unwrap();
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
        let fp_empty = cluster_canonical_fp128(&ctx_a, &empty_state, static_cnt).unwrap();
        assert_eq!(
            cluster_canonical_fp128(&ctx_a, &State(Box::new([empty_rec_set_a])), static_cnt)
                .unwrap(),
            fp_empty
        );
        assert_eq!(
            cluster_canonical_fp128(&ctx_b, &State(Box::new([empty_rec_set_b])), static_cnt)
                .unwrap(),
            fp_empty
        );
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
        };

        // Hold second item's shard mutex on the sync thread while background RPC ingests item 0.
        let guard = shared.shards[shard_b].lock().unwrap();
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
}
