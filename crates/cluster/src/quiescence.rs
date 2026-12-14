//! Two-phase epoch/credit distributed quiescence detector.
//!
//! Phase 1 polls every node and checks `active_workers == 0` across all nodes
//! with `sum(sent_count) == sum(recv_count) == S1`. Phase 2 polls every node a
//! second time after the Phase 1 barrier and requires every node STILL to report
//! `active_workers == 0`, invariant per-node `sent_count`/`recv_count`, and
//! `sum(sent_count) == S1` and `sum(recv_count) == S1`.

use std::future::Future;

/// Point-in-time quiescence counters reported by a single cluster node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeSnapshot {
    pub node_id: usize,
    pub sent_count: u64,
    pub recv_count: u64,
    pub active_workers: u64,
    pub distinct_count: u64,
    pub generated_count: u64,
    pub max_depth: u32,
    pub aborted: bool,
    pub checked_count: u64,
    pub queue_left: u64,
    pub graceful_exit: bool,
}

/// Global totals aggregated once two-phase quiescence confirms completion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClusterTotals {
    pub total_sent: u64,
    pub total_recv: u64,
    pub distinct_count: u64,
    pub generated_count: u64,
    pub max_depth: u32,
    pub checked_count: u64,
    pub queue_left: u64,
}

/// Outcome of running a two-phase quiescence check round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuiescenceDecision {
    Quiescent(ClusterTotals),
    NotReady,
    Aborted,
}

/// Evaluates Phase 1 snapshots across all nodes.
///
/// Returns `Ok(S1)` if all nodes are idle (`active_workers == 0`) and
/// `sum(sent) == sum(recv) == S1`.
///
/// # Errors
///
/// Returns `Err(QuiescenceDecision::Aborted)` if any node aborted, or
/// `Err(QuiescenceDecision::NotReady)` if workers are still active or messages
/// remain in flight.
pub fn evaluate_phase1(snapshots: &[NodeSnapshot]) -> Result<u64, QuiescenceDecision> {
    if snapshots.is_empty() {
        return Err(QuiescenceDecision::NotReady);
    }
    let any_exit = snapshots.iter().any(|s| s.graceful_exit);
    if any_exit && !snapshots.iter().all(|s| s.graceful_exit) {
        return Err(QuiescenceDecision::NotReady);
    }
    let mut total_sent = 0u128;
    let mut total_recv = 0u128;
    for snap in snapshots {
        if snap.aborted {
            return Err(QuiescenceDecision::Aborted);
        }
        if snap.active_workers > 0 {
            return Err(QuiescenceDecision::NotReady);
        }
        total_sent += u128::from(snap.sent_count);
        total_recv += u128::from(snap.recv_count);
    }
    if total_sent != total_recv {
        return Err(QuiescenceDecision::NotReady);
    }
    u64::try_from(total_sent).map_err(|_| QuiescenceDecision::NotReady)
}

/// Evaluates Phase 2 snapshots against Phase 1 and its balanced total `s1`.
///
/// Requires every node STILL to have `active_workers == 0`, identical per-node
/// `sent_count` and `recv_count` as in `phase1`, and `sum(sent) == sum(recv) == s1`.
#[must_use]
pub fn evaluate_phase2(
    phase1: &[NodeSnapshot],
    s1: u64,
    phase2: &[NodeSnapshot],
) -> QuiescenceDecision {
    if phase1.is_empty() || phase1.len() != phase2.len() {
        return QuiescenceDecision::NotReady;
    }

    let any_exit = phase2.iter().any(|s| s.graceful_exit);
    if any_exit && !phase2.iter().all(|s| s.graceful_exit) {
        return QuiescenceDecision::NotReady;
    }

    let mut total_sent = 0u128;
    let mut total_recv = 0u128;
    let mut distinct_count = 0u64;
    let mut generated_count = 0u64;
    let mut checked_count = 0u64;
    let mut queue_left = 0u64;
    let mut max_depth = 0u32;

    for (p1, p2) in phase1.iter().zip(phase2.iter()) {
        if p2.aborted {
            return QuiescenceDecision::Aborted;
        }
        if p2.active_workers > 0 {
            return QuiescenceDecision::NotReady;
        }
        if p1.node_id != p2.node_id
            || p1.sent_count != p2.sent_count
            || p1.recv_count != p2.recv_count
            || p1.graceful_exit != p2.graceful_exit
            || p1.queue_left != p2.queue_left
        {
            return QuiescenceDecision::NotReady;
        }
        total_sent += u128::from(p2.sent_count);
        total_recv += u128::from(p2.recv_count);
        distinct_count = distinct_count.saturating_add(p2.distinct_count);
        generated_count = generated_count.saturating_add(p2.generated_count);
        checked_count = checked_count.saturating_add(p2.checked_count);
        queue_left = queue_left.saturating_add(p2.queue_left);
        max_depth = max_depth.max(p2.max_depth);
    }

    let expected = u128::from(s1);
    if total_sent != expected || total_recv != expected {
        return QuiescenceDecision::NotReady;
    }

    QuiescenceDecision::Quiescent(ClusterTotals {
        total_sent: s1,
        total_recv: s1,
        distinct_count,
        generated_count,
        max_depth,
        checked_count,
        queue_left,
    })
}

/// Runs one two-phase quiescence check using `poll(epoch)`.
///
/// # Errors
///
/// Propagates any transport or RPC error returned by `poll`.
pub async fn check_two_phase<F, Fut>(
    epoch: &mut u64,
    mut poll: F,
) -> Result<QuiescenceDecision, String>
where
    F: FnMut(u64) -> Fut,
    Fut: Future<Output = Result<Vec<NodeSnapshot>, String>>,
{
    *epoch = epoch.saturating_add(1);
    let phase1 = poll(*epoch).await?;
    let s1 = match evaluate_phase1(&phase1) {
        Ok(s1) => s1,
        Err(decision) => return Ok(decision),
    };

    *epoch = epoch.saturating_add(1);
    let phase2 = poll(*epoch).await?;
    Ok(evaluate_phase2(&phase1, s1, &phase2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    fn snap(node_id: usize, sent_count: u64, recv_count: u64, active_workers: u64) -> NodeSnapshot {
        NodeSnapshot {
            node_id,
            sent_count,
            recv_count,
            active_workers,
            distinct_count: 10,
            generated_count: 20,
            max_depth: u32::try_from(node_id + 1).unwrap_or(0),
            aborted: false,
            checked_count: 10,
            queue_left: 0,
            graceful_exit: false,
        }
    }

    fn run_async<F: Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("build current-thread runtime")
            .block_on(fut)
    }

    /// Mutated single-phase detector used strictly to prove Phase 2 is required.
    fn single_phase_mutation_check(phase1: &[NodeSnapshot]) -> QuiescenceDecision {
        match evaluate_phase1(phase1) {
            Ok(s1) => QuiescenceDecision::Quiescent(ClusterTotals {
                total_sent: s1,
                total_recv: s1,
                distinct_count: phase1.iter().map(|s| s.distinct_count).sum(),
                generated_count: phase1.iter().map(|s| s.generated_count).sum(),
                max_depth: phase1.iter().map(|s| s.max_depth).max().unwrap_or(0),
                checked_count: phase1.iter().map(|s| s.checked_count).sum(),
                queue_left: phase1.iter().map(|s| s.queue_left).sum(),
            }),
            Err(d) => d,
        }
    }

    #[test]
    fn terminates_when_both_phases_agree_and_aggregates_totals() {
        let p1 = vec![snap(0, 12, 8, 0), snap(1, 8, 12, 0)];
        let p2 = p1.clone();
        let mut responses = VecDeque::from(vec![p1, p2]);
        let mut epoch = 0u64;

        let decision = run_async(check_two_phase(&mut epoch, |_ep| {
            let next = responses.pop_front().expect("snapshot");
            async move { Ok(next) }
        }))
        .unwrap();

        assert_eq!(epoch, 2);
        assert_eq!(
            decision,
            QuiescenceDecision::Quiescent(ClusterTotals {
                total_sent: 20,
                total_recv: 20,
                distinct_count: 20,
                generated_count: 40,
                max_depth: 2,
                checked_count: 20,
                queue_left: 0,
            })
        );
    }

    #[test]
    fn phase1_rejects_active_worker_and_in_flight_mismatch_without_phase2() {
        let mut epoch = 0u64;
        let mut calls = 0usize;
        let decision = run_async(check_two_phase(&mut epoch, |_ep| {
            calls += 1;
            async move { Ok(vec![snap(0, 5, 5, 1), snap(1, 5, 5, 0)]) }
        }))
        .unwrap();
        assert_eq!(decision, QuiescenceDecision::NotReady);
        assert_eq!(calls, 1, "active worker in Phase 1 should short-circuit");

        let mut calls2 = 0usize;
        let decision2 = run_async(check_two_phase(&mut epoch, |_ep| {
            calls2 += 1;
            async move { Ok(vec![snap(0, 6, 5, 0), snap(1, 5, 5, 0)]) }
        }))
        .unwrap();
        assert_eq!(decision2, QuiescenceDecision::NotReady);
        assert_eq!(calls2, 1, "in-flight state in Phase 1 should short-circuit");
    }

    #[test]
    fn mutation_proves_phase2_is_strictly_required_for_staggered_reads() {
        // Adversarial asynchronous poll schedule:
        // t=0: Coordinator polls Node 0 -> (sent=1, recv=1, active=0).
        // t=1: Node 1 (previously active) sends message m to Node 0 (N1: sent=2).
        // t=2: Node 0 receives m (N0: recv=2, active=1) and sends reply m2 to Node 1
        //      (N0: sent=2, active=1 — Node 0 still has local work!).
        // t=3: Node 1 receives m2 and goes idle (N1: sent=2, recv=2, active=0).
        // t=4: Coordinator finishes Phase 1 by polling Node 1 -> (sent=2, recv=2, active=0).
        //
        // Phase 1 sees N0=(1,1,0) and N1=(2,2,0): sum(sent) == sum(recv) == 3, all active == 0!
        let staggered_phase1 = vec![snap(0, 1, 1, 0), snap(1, 2, 2, 0)];

        // Mutation check: a single-phase detector FALSIFIES termination here!
        assert_eq!(
            single_phase_mutation_check(&staggered_phase1),
            QuiescenceDecision::Quiescent(ClusterTotals {
                total_sent: 3,
                total_recv: 3,
                distinct_count: 20,
                generated_count: 40,
                max_depth: 2,
                checked_count: 20,
                queue_left: 0,
            })
        );

        // Case A: In Phase 2, Node 0 is still active (active_workers=1).
        let phase2_still_active = vec![snap(0, 2, 2, 1), snap(1, 2, 2, 0)];
        let mut resp_a = VecDeque::from(vec![staggered_phase1.clone(), phase2_still_active]);
        let mut epoch = 0u64;
        let dec_a = run_async(check_two_phase(&mut epoch, |_| {
            let next = resp_a.pop_front().unwrap();
            async move { Ok(next) }
        }))
        .unwrap();
        assert_eq!(dec_a, QuiescenceDecision::NotReady);

        // Case B: Even if Node 0 finished before Phase 2 (all active_workers == 0 again!),
        // sum(sent) == 4 != S1 (3), so Phase 2 STILL rejects premature termination!
        let phase2_advanced_counts = vec![snap(0, 2, 2, 0), snap(1, 2, 2, 0)];
        let mut resp_b = VecDeque::from(vec![staggered_phase1, phase2_advanced_counts]);
        let dec_b = run_async(check_two_phase(&mut epoch, |_| {
            let next = resp_b.pop_front().unwrap();
            async move { Ok(next) }
        }))
        .unwrap();
        assert_eq!(dec_b, QuiescenceDecision::NotReady);
    }

    #[test]
    fn phase2_rejects_per_node_shift_with_equal_sum() {
        let p1 = vec![snap(0, 5, 5, 0), snap(1, 5, 5, 0)];
        let p2 = vec![snap(0, 6, 5, 0), snap(1, 4, 5, 0)];
        assert_eq!(evaluate_phase2(&p1, 10, &p2), QuiescenceDecision::NotReady);
    }

    #[test]
    fn aborted_status_short_circuits_in_both_phases() {
        let mut s_abort = snap(1, 1, 1, 0);
        s_abort.aborted = true;
        let p1_abort = vec![snap(0, 1, 1, 0), s_abort];
        assert_eq!(evaluate_phase1(&p1_abort), Err(QuiescenceDecision::Aborted));

        let p1_ok = vec![snap(0, 1, 1, 0), snap(1, 1, 1, 0)];
        assert_eq!(
            evaluate_phase2(&p1_ok, 2, &p1_abort),
            QuiescenceDecision::Aborted
        );
    }
}
