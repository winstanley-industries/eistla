//! `SYMMETRY` subgroup construction and fast canonical 128-bit state fingerprinting.
//!
//! Matches TLC's `MVPerms.permutationSubgroup` closure semantics and
//! `TLCStateMut.fingerPrint()` canonical representative selection without ever
//! permuting states stored in the BFS queue or counterexample traces.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use eistla_ir::{
    AVal, AtomId, Bump, EvalError, EvalErrorKind, EvalResult, Perm, ShapeTable, Span, State, Value,
    collect_atoms_mask_until, fingerprint128_aval_id_fast, fingerprint128_aval_sym_fast,
    fingerprint128_dense_atom_func_multi_perm, fingerprint128_state_from_vars,
    fingerprint128_values,
};

const MAX_SYM_PARENT_CELLS: usize = 4096;

/// Worker-local cache storing `fp(p(parent[v]))` across children of a single BFS parent state
/// so unchanged variables eliminate non-matching permutations without re-hashing.
#[derive(Clone, Debug)]
pub struct SymParentCache {
    valid_perms: [u64; 64],
    fps: Vec<u128>,
    tier0_valid_mask: u64,
    tier0_fps: [u128; 64],
    order_keys: [(u8, usize); 64],
    order_valid_mask: u64,
    wide_epoch: u32,
    wide_entries: Vec<(u32, u128)>,
    wide_tier0: Vec<(u32, u128)>,
    num_perms: usize,
    num_vars: usize,
    seed_perm: Option<u32>,
    use_fast_bitmask: bool,
    enabled: bool,
}

impl Default for SymParentCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SymParentCache {
    /// Creates an empty reusable [`SymParentCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            valid_perms: [0u64; 64],
            fps: Vec::new(),
            tier0_valid_mask: 0,
            tier0_fps: [0u128; 64],
            order_keys: [(0, 0); 64],
            order_valid_mask: 0,
            wide_epoch: 1,
            wide_entries: Vec::new(),
            wide_tier0: Vec::new(),
            num_perms: 0,
            num_vars: 0,
            seed_perm: None,
            use_fast_bitmask: false,
            enabled: false,
        }
    }

    /// Resets the cache for a new parent state in O(1), optionally seeding the winning
    /// parent permutation's variable fingerprints.
    pub fn begin_parent(
        &mut self,
        num_perms: usize,
        num_vars: usize,
        seed_perm: Option<u32>,
        seed_var_fps: Option<&[u128]>,
    ) {
        self.seed_perm = seed_perm;
        self.order_valid_mask = 0;
        self.tier0_valid_mask = 0;
        let total = num_perms.saturating_mul(num_vars);
        if total == 0 || total > MAX_SYM_PARENT_CELLS {
            self.enabled = false;
            return;
        }
        self.enabled = true;
        self.num_perms = num_perms;
        self.num_vars = num_vars;
        if num_vars <= 64 && num_perms <= 64 {
            self.use_fast_bitmask = true;
            self.valid_perms[..num_vars].fill(0);
            if self.fps.len() < total {
                self.fps.resize(total, 0);
            }
            if let (Some(sp), Some(fps)) = (seed_perm, seed_var_fps)
                && let Ok(sp_usize) = usize::try_from(sp)
                && sp_usize < num_perms
                && fps.len() >= num_vars
            {
                let bit = 1u64 << sp_usize;
                for (v, &fp) in fps[..num_vars].iter().enumerate() {
                    self.valid_perms[v] |= bit;
                    self.fps[v * num_perms + sp_usize] = fp;
                }
            }
        } else {
            self.use_fast_bitmask = false;
            if self.wide_entries.len() < total {
                self.wide_entries.resize(total, (0, 0));
            }
            if self.wide_tier0.len() < num_vars {
                self.wide_tier0.resize(num_vars, (0, 0));
            }
            self.wide_epoch = self.wide_epoch.wrapping_add(1);
            if self.wide_epoch == 0 {
                self.wide_epoch = 1;
                for e in &mut self.wide_entries {
                    e.0 = 0;
                }
                for e in &mut self.wide_tier0 {
                    e.0 = 0;
                }
            }
            if let (Some(sp), Some(fps)) = (seed_perm, seed_var_fps)
                && let Ok(sp_usize) = usize::try_from(sp)
                && sp_usize < num_perms
                && fps.len() >= num_vars
            {
                for (v, &fp) in fps[..num_vars].iter().enumerate() {
                    self.wide_entries[v * num_perms + sp_usize] = (self.wide_epoch, fp);
                }
            }
        }
    }

    #[inline]
    const fn get_order_key(&self, var_idx: usize) -> Option<(u8, usize)> {
        if self.enabled && var_idx < 64 && ((self.order_valid_mask >> var_idx) & 1) != 0 {
            Some(self.order_keys[var_idx])
        } else {
            None
        }
    }

    #[inline]
    const fn put_order_key(&mut self, var_idx: usize, key: (u8, usize)) {
        if self.enabled && var_idx < 64 {
            self.order_keys[var_idx] = key;
            self.order_valid_mask |= 1u64 << var_idx;
        }
    }

    #[inline]
    fn get_tier0(&self, var_idx: usize) -> Option<u128> {
        if !self.enabled {
            return None;
        }
        if self.use_fast_bitmask {
            if var_idx < 64 && ((self.tier0_valid_mask >> var_idx) & 1) != 0 {
                return Some(self.tier0_fps[var_idx]);
            }
            return self.seed_perm.and_then(|sp| self.get(sp, var_idx));
        }
        if let Some(&(ep, fp)) = self.wide_tier0.get(var_idx)
            && ep == self.wide_epoch
        {
            return Some(fp);
        }
        self.seed_perm.and_then(|sp| self.get(sp, var_idx))
    }

    #[inline]
    fn put_tier0(&mut self, var_idx: usize, fp: u128) {
        if !self.enabled {
            return;
        }
        if self.use_fast_bitmask {
            if var_idx < 64 {
                self.tier0_fps[var_idx] = fp;
                self.tier0_valid_mask |= 1u64 << var_idx;
            }
            return;
        }
        if let Some(cell) = self.wide_tier0.get_mut(var_idx) {
            *cell = (self.wide_epoch, fp);
        }
    }

    #[inline]
    fn get(&self, perm_idx: u32, var_idx: usize) -> Option<u128> {
        if !self.enabled {
            return None;
        }
        let p = usize::try_from(perm_idx).ok()?;
        if var_idx >= self.num_vars || p >= self.num_perms {
            return None;
        }
        if self.use_fast_bitmask {
            if ((self.valid_perms[var_idx] >> p) & 1) != 0 {
                return Some(self.fps[var_idx * self.num_perms + p]);
            }
            return None;
        }
        let slot = var_idx * self.num_perms + p;
        let &(ep, fp) = self.wide_entries.get(slot)?;
        if ep == self.wide_epoch {
            Some(fp)
        } else {
            None
        }
    }

    #[inline]
    fn put(&mut self, perm_idx: u32, var_idx: usize, fp: u128) {
        if !self.enabled {
            return;
        }
        let Ok(p) = usize::try_from(perm_idx) else {
            return;
        };
        if var_idx >= self.num_vars || p >= self.num_perms {
            return;
        }
        if self.use_fast_bitmask {
            self.valid_perms[var_idx] |= 1u64 << p;
            self.fps[var_idx * self.num_perms + p] = fp;
            return;
        }
        let slot = var_idx * self.num_perms + p;
        if let Some(cell) = self.wide_entries.get_mut(slot) {
            *cell = (self.wide_epoch, fp);
        }
    }

    #[cfg(test)]
    pub(crate) const fn set_wide_epoch_for_test(&mut self, epoch: u32) {
        self.wide_epoch = epoch;
    }

    #[cfg(test)]
    pub(crate) fn get_for_test(&self, perm_idx: u32, var_idx: usize) -> Option<u128> {
        self.get(perm_idx, var_idx)
    }
}

#[derive(Clone, Debug)]
struct CompiledPerm {
    perm: Perm,
    moved_mask_lo: u64,
    moved_extra: Vec<bool>,
    any_moved_high: bool,
}

impl CompiledPerm {
    fn from_perm(perm: Perm) -> Self {
        let mut moved_mask_lo = 0u64;
        let slice = perm.as_slice();
        let extra_len = slice.len().saturating_sub(64);
        let mut moved_extra = vec![false; extra_len];
        let mut any_moved_high = false;
        for (idx, &target) in slice.iter().enumerate() {
            if usize::from(target.0) != idx {
                if idx < 64 {
                    moved_mask_lo |= 1u64 << idx;
                } else {
                    moved_extra[idx - 64] = true;
                    any_moved_high = true;
                }
            }
        }
        Self {
            perm,
            moved_mask_lo,
            moved_extra,
            any_moved_high,
        }
    }

    #[inline]
    fn moves_any(&self, atoms_lo: u64, extra_atoms: &[AtomId]) -> bool {
        if (atoms_lo & self.moved_mask_lo) != 0 {
            return true;
        }
        for &atom in extra_atoms {
            let idx = usize::from(atom.0);
            if idx >= 64 && self.moved_extra.get(idx - 64).copied().unwrap_or(false) {
                return true;
            }
        }
        false
    }

    #[inline]
    const fn moves_any_fast(&self, atoms_lo: u64, has_high: bool) -> bool {
        (atoms_lo & self.moved_mask_lo) != 0 || (has_high && self.any_moved_high)
    }
}

/// Symmetry group of model-value permutations closed under composition.
#[derive(Clone, Debug, Default)]
pub struct SymmetryGroup {
    all_perms: Vec<Perm>,
    non_id: Vec<CompiledPerm>,
    all_moved_mask: u64,
    any_moved_high: bool,
}

impl SymmetryGroup {
    /// Empty (trivial) symmetry group with no non-identity permutations.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Validates a TLA+ set of model-value bijection functions and computes its
    /// full subgroup closure under composition (`MVPerms.permutationSubgroup`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `set_val` is not a finite set or any element is
    /// not a bijection function over model values.
    pub fn from_tla_set(set_val: &Value, num_atoms: usize, span: Span) -> EvalResult<Self> {
        set_val.ensure_is_set(span)?;
        let elems = set_val.enumerate_at(span)?;

        let mut generators = Vec::new();
        for elem in elems {
            let perm = parse_bijection(&elem, num_atoms, span)?;
            if !perm.is_identity() {
                generators.push(perm);
            }
        }

        let id = Perm::identity(num_atoms);
        if generators.is_empty() {
            return Ok(Self {
                all_perms: vec![id],
                non_id: Vec::new(),
                all_moved_mask: 0,
                any_moved_high: false,
            });
        }

        let mut seen = HashSet::new();
        let mut group = Vec::new();
        seen.insert(id.clone());
        group.push(id);

        for g in &generators {
            if seen.insert(g.clone()) {
                group.push(g.clone());
            }
        }

        let mut cursor = 1usize;
        while cursor < group.len() {
            let p = group[cursor].clone();
            cursor += 1;
            for g in &generators {
                for cand in [g.compose(&p), p.compose(g)] {
                    if seen.insert(cand.clone()) {
                        group.push(cand);
                    }
                }
            }
        }

        let non_id: Vec<CompiledPerm> = group
            .iter()
            .filter(|p| !p.is_identity())
            .cloned()
            .map(CompiledPerm::from_perm)
            .collect();
        let all_moved_mask = non_id.iter().fold(0u64, |acc, cp| acc | cp.moved_mask_lo);
        let any_moved_high = non_id.iter().any(|cp| cp.any_moved_high);

        Ok(Self {
            all_perms: group,
            non_id,
            all_moved_mask,
            any_moved_high,
        })
    }

    /// Returns all permutations in the closed subgroup (empty when no `SYMMETRY` is active).
    #[must_use]
    pub fn perms(&self) -> &[Perm] {
        &self.all_perms
    }

    /// Returns `true` if there are no non-identity permutations in this group.
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        self.non_id.is_empty()
    }

    /// Computes the canonical 128-bit fingerprint of `state` under this symmetry group
    /// without mutating or replacing `state`.
    ///
    /// Uses fast-path identity checks (skipping variables whose atoms are all fixed by
    /// a permutation) and per-variable lexicographical short-circuiting.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any variable value contains an infinite `LazySet`.
    pub fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
        if self.non_id.is_empty() {
            return state.fingerprint128();
        }

        let n_vars = state.0.len();
        if n_vars == 0 {
            return state.fingerprint128();
        }

        let mut var_atoms_lo = Vec::with_capacity(n_vars);
        let mut var_extra_atoms = Vec::with_capacity(n_vars);
        let mut any_atom = false;
        for val in &state.0 {
            let mut lo = 0u64;
            let mut extra = Vec::new();
            collect_atoms(val, &mut lo, &mut extra);
            if lo != 0 || !extra.is_empty() {
                any_atom = true;
            }
            var_atoms_lo.push(lo);
            var_extra_atoms.push(extra);
        }

        if !any_atom {
            return state.fingerprint128();
        }

        let mut best: Vec<Value> = state.0.to_vec();
        for cperm in &self.non_id {
            let mut var_idx = 0usize;
            while var_idx < n_vars {
                let perm_buf = if cperm.moves_any(var_atoms_lo[var_idx], &var_extra_atoms[var_idx])
                {
                    Some(state.0[var_idx].permute(&cperm.perm))
                } else {
                    None
                };
                let cand_ref: &Value = perm_buf.as_ref().unwrap_or(&state.0[var_idx]);
                match cand_ref.cmp(&best[var_idx]) {
                    Ordering::Greater => break,
                    Ordering::Equal => {
                        var_idx += 1;
                    }
                    Ordering::Less => {
                        best[var_idx] = perm_buf.unwrap_or_else(|| state.0[var_idx].clone());
                        for rest in (var_idx + 1)..n_vars {
                            best[rest] =
                                if cperm.moves_any(var_atoms_lo[rest], &var_extra_atoms[rest]) {
                                    state.0[rest].permute(&cperm.perm)
                                } else {
                                    state.0[rest].clone()
                                };
                        }
                        break;
                    }
                }
            }
        }

        fingerprint128_values(&best)
    }

    /// Zero-allocation canonical 128-bit fingerprint over an [`AVal`] state slice.
    ///
    /// Computes the orbit-invariant lexicographic minimum over [`AVal`] variables scheduled
    /// by `sym_var_order_key`, pruning candidate permutations on cheap variables before
    /// hashing heavy containers.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any state variable holds an infinite `LazySet`.
    #[inline]
    pub fn canonical_fp128_aval(
        &self,
        state: &[AVal<'_>],
        shapes: &ShapeTable,
    ) -> EvalResult<u128> {
        let (fp, _) =
            self.canonical_fp128_aval_incremental(state, None, u128::MAX, shapes, None, &mut [])?;
        Ok(fp)
    }

    /// Incremental, orbit-invariant canonical 128-bit state fingerprinting with parent caching
    /// and early lexicographic permutation pruning.
    ///
    /// When `out_var_fps.len() == state.len()`, writes the winning permutation's per-variable
    /// fingerprints into `out_var_fps` and returns `(state_fp128, winning_perm_idx)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if any state variable holds an infinite `LazySet`.
    #[inline]
    pub fn canonical_fp128_aval_incremental(
        &self,
        state: &[AVal<'_>],
        parent: Option<&[AVal<'_>]>,
        changed_vars: u128,
        shapes: &ShapeTable,
        parent_cache: Option<&mut SymParentCache>,
        out_var_fps: &mut [u128],
    ) -> EvalResult<(u128, u32)> {
        if state.iter().any(|v| v.has_lazy_set()) {
            let scratch = Bump::new();
            let mut canon = Vec::with_capacity(state.len());
            for &v in state {
                canon.push(v.canonicalize_finite_lazy_sets(&scratch, shapes, Span::default())?);
            }
            return self.canonical_fp128_aval_inner(
                &canon,
                None,
                u128::MAX,
                shapes,
                None,
                out_var_fps,
            );
        }
        self.canonical_fp128_aval_inner(
            state,
            parent,
            changed_vars,
            shapes,
            parent_cache,
            out_var_fps,
        )
    }

    #[inline]
    fn canonical_fp128_aval_inner(
        &self,
        state: &[AVal<'_>],
        parent: Option<&[AVal<'_>]>,
        changed_vars: u128,
        shapes: &ShapeTable,
        parent_cache: Option<&mut SymParentCache>,
        out_var_fps: &mut [u128],
    ) -> EvalResult<(u128, u32)> {
        let n_vars = state.len();
        if n_vars == 0 {
            return Ok((fingerprint128_state_from_vars(&[]), 0));
        }
        if self.non_id.is_empty() {
            let mut stack_fps = [0u128; 64];
            if n_vars <= 64 {
                for v in 0..n_vars {
                    stack_fps[v] = fingerprint128_aval_id_fast(state[v], shapes)?;
                }
                if out_var_fps.len() == n_vars {
                    out_var_fps.copy_from_slice(&stack_fps[..n_vars]);
                }
                return Ok((fingerprint128_state_from_vars(&stack_fps[..n_vars]), 0));
            }
            let mut vec_fps = Vec::with_capacity(n_vars);
            for &val in state {
                vec_fps.push(fingerprint128_aval_id_fast(val, shapes)?);
            }
            if out_var_fps.len() == n_vars {
                out_var_fps.copy_from_slice(&vec_fps);
            }
            return Ok((fingerprint128_state_from_vars(&vec_fps), 0));
        }

        if n_vars <= 16 && self.all_perms.len() <= 16 {
            return self.canonical_fp128_aval_fixed::<16, 16>(
                state,
                parent,
                changed_vars,
                shapes,
                parent_cache,
                out_var_fps,
            );
        }
        if n_vars <= 64 && self.all_perms.len() <= 64 {
            return self.canonical_fp128_aval_fixed::<64, 64>(
                state,
                parent,
                changed_vars,
                shapes,
                parent_cache,
                out_var_fps,
            );
        }

        self.canonical_fp128_aval_wide(
            state,
            parent,
            changed_vars,
            shapes,
            parent_cache,
            out_var_fps,
        )
    }

    #[inline]
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn canonical_fp128_aval_fixed<const MAX_V: usize, const MAX_P: usize>(
        &self,
        state: &[AVal<'_>],
        parent: Option<&[AVal<'_>]>,
        changed_vars: u128,
        shapes: &ShapeTable,
        mut parent_cache: Option<&mut SymParentCache>,
        out_var_fps: &mut [u128],
    ) -> EvalResult<(u128, u32)> {
        let n_vars = state.len();
        let n_perms = self.all_perms.len();
        debug_assert!(n_vars <= MAX_V && n_vars <= 64 && n_perms <= MAX_P && n_perms > 0);
        let id_uses_none = !self.any_moved_high && self.all_perms[0].len() <= 64;

        let mut order_keys = [0u64; MAX_V];
        let mut non_tier0_len = 0usize;
        let mut unchanged_mask = 0u64;
        let mut fallback_fps = [0u128; MAX_V];
        let dst_fps: &mut [u128] = if out_var_fps.len() == n_vars {
            out_var_fps
        } else {
            &mut fallback_fps[..n_vars]
        };

        for v in 0..n_vars {
            let val = state[v];
            let unchanged =
                parent.is_some_and(|p| (changed_vars >> v) & 1 == 0 || val.bitwise_eq(p[v]));
            if unchanged {
                unchanged_mask |= 1u64 << v;
            }
            let (tier, wt) = if unchanged
                && let Some(ref c) = parent_cache
                && let Some(hit) = c.get_order_key(v)
            {
                hit
            } else {
                let k = val.sym_var_order_key(self.any_moved_high);
                if unchanged && let Some(ref mut c) = parent_cache {
                    c.put_order_key(v, k);
                }
                k
            };
            if tier == 0 {
                let fp = if unchanged
                    && let Some(ref c) = parent_cache
                    && let Some(hit) = c.get_tier0(v)
                {
                    hit
                } else {
                    let computed = fingerprint128_aval_id_fast(val, shapes)?;
                    if unchanged && let Some(ref mut c) = parent_cache {
                        c.put_tier0(v, computed);
                    }
                    computed
                };
                dst_fps[v] = fp;
            } else {
                let wt_u32 = u32::try_from(wt).unwrap_or(u32::MAX);
                order_keys[non_tier0_len] =
                    (u64::from(tier) << 40) | (u64::from(wt_u32) << 8) | (v as u64);
                non_tier0_len += 1;
            }
        }
        // Insertion sort on packed `(tier, wt, var_idx)` keys.
        for i in 1..non_tier0_len {
            let key = order_keys[i];
            let mut j = i;
            while j > 0 && order_keys[j - 1] > key {
                order_keys[j] = order_keys[j - 1];
                j -= 1;
            }
            order_keys[j] = key;
        }

        let mut active = [0u16; MAX_P];
        for (idx, slot) in active[..n_perms].iter_mut().enumerate() {
            *slot = u16::try_from(idx).unwrap_or(0);
        }
        let mut active_len = n_perms;
        let mut perm_fps_buf = [0u128; MAX_P];

        for &packed in &order_keys[..non_tier0_len] {
            let wt = ((packed >> 8) & 0xFFFF_FFFF) as usize;
            let v = (packed & 0xFF) as usize;
            let val = state[v];
            let unchanged = ((unchanged_mask >> v) & 1) != 0;

            if active_len == 1 {
                let p_idx = active[0];
                let fp = if unchanged
                    && let Some(ref c) = parent_cache
                    && let Some(hit) = c.get(u32::from(p_idx), v)
                {
                    hit
                } else {
                    let computed = if p_idx == 0 && id_uses_none {
                        fingerprint128_aval_id_fast(val, shapes)?
                    } else {
                        let perm = &self.all_perms[usize::from(p_idx)];
                        fingerprint128_aval_sym_fast(
                            val,
                            shapes,
                            perm,
                            self.any_moved_high || perm.len() > 64,
                        )?
                    };
                    if unchanged && let Some(ref mut c) = parent_cache {
                        c.put(u32::from(p_idx), v, computed);
                    }
                    computed
                };
                dst_fps[v] = fp;
            } else if !unchanged
                && val.is_dense_atom_func()
                && fingerprint128_dense_atom_func_multi_perm(
                    val,
                    shapes,
                    &self.all_perms,
                    &active[..active_len],
                    id_uses_none,
                    self.any_moved_high,
                    &mut perm_fps_buf[..active_len],
                )?
            {
                let mut min_fp = 0u128;
                let mut next_len = 0usize;
                for ai in 0..active_len {
                    let p_idx = active[ai];
                    let fp = perm_fps_buf[ai];
                    if ai == 0 || fp < min_fp {
                        min_fp = fp;
                        active[0] = p_idx;
                        next_len = 1;
                    } else if fp == min_fp {
                        active[next_len] = p_idx;
                        next_len += 1;
                    }
                }
                active_len = next_len;
                dst_fps[v] = min_fp;
            } else {
                let mut atoms_mask: Option<(u64, bool)> = None;
                let mut min_fp = 0u128;
                let mut next_len = 0usize;
                let mut fixed_fp: Option<u128> = None;
                for ai in 0..active_len {
                    let p_idx = active[ai];
                    let fp = if unchanged
                        && let Some(ref c) = parent_cache
                        && let Some(hit) = c.get(u32::from(p_idx), v)
                    {
                        if p_idx == 0 {
                            fixed_fp = Some(hit);
                        }
                        hit
                    } else if p_idx == 0 {
                        let computed = if let Some(f) = fixed_fp {
                            f
                        } else {
                            let h = if id_uses_none {
                                fingerprint128_aval_id_fast(val, shapes)?
                            } else {
                                let perm0 = &self.all_perms[0];
                                fingerprint128_aval_sym_fast(
                                    val,
                                    shapes,
                                    perm0,
                                    self.any_moved_high || perm0.len() > 64,
                                )?
                            };
                            fixed_fp = Some(h);
                            h
                        };
                        if unchanged && let Some(ref mut c) = parent_cache {
                            c.put(u32::from(p_idx), v, computed);
                        }
                        computed
                    } else if wt > 8 && active_len >= 4 {
                        let (lo, high) = *atoms_mask.get_or_insert_with(|| {
                            collect_atoms_mask_until(val, self.all_moved_mask, self.any_moved_high)
                        });
                        let is_fixed = !self.all_perms_moves(p_idx, lo, high);
                        let computed = if is_fixed {
                            if let Some(f) = fixed_fp {
                                f
                            } else {
                                let h = if id_uses_none {
                                    fingerprint128_aval_id_fast(val, shapes)?
                                } else {
                                    let perm0 = &self.all_perms[0];
                                    fingerprint128_aval_sym_fast(
                                        val,
                                        shapes,
                                        perm0,
                                        self.any_moved_high || perm0.len() > 64,
                                    )?
                                };
                                fixed_fp = Some(h);
                                h
                            }
                        } else {
                            let perm = &self.all_perms[usize::from(p_idx)];
                            fingerprint128_aval_sym_fast(
                                val,
                                shapes,
                                perm,
                                self.any_moved_high || perm.len() > 64,
                            )?
                        };
                        if unchanged && let Some(ref mut c) = parent_cache {
                            c.put(u32::from(p_idx), v, computed);
                        }
                        computed
                    } else {
                        let perm = &self.all_perms[usize::from(p_idx)];
                        let computed = fingerprint128_aval_sym_fast(
                            val,
                            shapes,
                            perm,
                            self.any_moved_high || perm.len() > 64,
                        )?;
                        if unchanged && let Some(ref mut c) = parent_cache {
                            c.put(u32::from(p_idx), v, computed);
                        }
                        computed
                    };
                    if ai == 0 || fp < min_fp {
                        min_fp = fp;
                        active[0] = p_idx;
                        next_len = 1;
                    } else if fp == min_fp {
                        active[next_len] = p_idx;
                        next_len += 1;
                    }
                }
                active_len = next_len;
                dst_fps[v] = min_fp;
            }
        }

        Ok((
            fingerprint128_state_from_vars(dst_fps),
            u32::from(active[0]),
        ))
    }

    #[inline]
    fn all_perms_moves(&self, perm_idx: u16, lo: u64, high: bool) -> bool {
        debug_assert!(perm_idx > 0);
        self.non_id[usize::from(perm_idx - 1)].moves_any_fast(lo, high)
    }

    #[cold]
    fn canonical_fp128_aval_wide(
        &self,
        state: &[AVal<'_>],
        parent: Option<&[AVal<'_>]>,
        changed_vars: u128,
        shapes: &ShapeTable,
        mut parent_cache: Option<&mut SymParentCache>,
        out_var_fps: &mut [u128],
    ) -> EvalResult<(u128, u32)> {
        let n_vars = state.len();
        let n_perms = self.all_perms.len();
        let id_uses_none = !self.any_moved_high && self.all_perms[0].len() <= 64;
        let mut order: Vec<(u8, usize, usize)> = (0..n_vars)
            .map(|v| {
                let (t, w) = state[v].sym_var_order_key(self.any_moved_high);
                (t, w, v)
            })
            .collect();
        order.sort_unstable();

        let mut active: Vec<usize> = (0..n_perms).collect();
        let mut best_var_fps = vec![0u128; n_vars];

        for &(_, _, v) in &order {
            let val = state[v];
            let unchanged = parent
                .is_some_and(|p| (v < 128 && (changed_vars >> v) & 1 == 0) || val.bitwise_eq(p[v]));
            let mut min_fp = 0u128;
            let mut next_active = Vec::with_capacity(active.len());
            for (ai, &p_idx) in active.iter().enumerate() {
                let p_u32 = u32::try_from(p_idx).unwrap_or(u32::MAX);
                let fp = if unchanged
                    && p_u32 != u32::MAX
                    && let Some(ref c) = parent_cache
                    && let Some(hit) = c.get(p_u32, v)
                {
                    hit
                } else {
                    let computed = if p_idx == 0 && id_uses_none {
                        fingerprint128_aval_id_fast(val, shapes)?
                    } else {
                        let perm = &self.all_perms[p_idx];
                        fingerprint128_aval_sym_fast(
                            val,
                            shapes,
                            perm,
                            self.any_moved_high || perm.len() > 64,
                        )?
                    };
                    if unchanged
                        && p_u32 != u32::MAX
                        && let Some(ref mut c) = parent_cache
                    {
                        c.put(p_u32, v, computed);
                    }
                    computed
                };
                if ai == 0 || fp < min_fp {
                    min_fp = fp;
                    next_active.clear();
                    next_active.push(p_idx);
                } else if fp == min_fp {
                    next_active.push(p_idx);
                }
            }
            active = next_active;
            best_var_fps[v] = min_fp;
        }

        if out_var_fps.len() == n_vars {
            out_var_fps.copy_from_slice(&best_var_fps);
        }
        let win = u32::try_from(active[0]).unwrap_or(0);
        Ok((fingerprint128_state_from_vars(&best_var_fps), win))
    }
}

fn parse_bijection(elem: &Value, num_atoms: usize, span: Span) -> EvalResult<Perm> {
    match elem {
        Value::Seq(items) if items.is_empty() => Ok(Perm::identity(num_atoms)),
        Value::AtomFunc(entries) => {
            let mut domain_set = HashSet::with_capacity(entries.len());
            let mut image_set = HashSet::with_capacity(entries.len());
            let mut pairs = HashMap::with_capacity(entries.len());
            let mut max_atom_idx = num_atoms;

            for (dom, val) in entries.iter() {
                let Value::Atom(target) = val else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "SYMMETRY permutation codomain must contain only model values"
                                .to_owned(),
                        },
                        span,
                    ));
                };
                if !domain_set.insert(*dom) || !image_set.insert(*target) {
                    return Err(EvalError::new(
                        EvalErrorKind::ConfigError {
                            message: "SYMMETRY permutation is not injective".to_owned(),
                        },
                        span,
                    ));
                }
                max_atom_idx = max_atom_idx
                    .max(usize::from(dom.0) + 1)
                    .max(usize::from(target.0) + 1);
                pairs.insert(*dom, *target);
            }

            if domain_set != image_set {
                return Err(EvalError::new(
                    EvalErrorKind::ConfigError {
                        message: "SYMMETRY permutation must map a set of model values onto itself"
                            .to_owned(),
                    },
                    span,
                ));
            }

            let mut map: Vec<AtomId> = (0..max_atom_idx)
                .map(|i| AtomId(u16::try_from(i).expect("atom index fits u16")))
                .collect();
            for (dom, target) in pairs {
                map[usize::from(dom.0)] = target;
            }
            Ok(Perm::from_mapping(map))
        }
        _ => Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: "SYMMETRY set must consist of model-value bijection functions".to_owned(),
            },
            span,
        )),
    }
}

fn collect_atoms(val: &Value, lo: &mut u64, extra: &mut Vec<AtomId>) {
    match val {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Real(_, _)
        | Value::Infinity(_)
        | Value::Str(_)
        | Value::IntRange(_, _) => {}
        Value::Atom(a) => {
            if a.0 < 64 {
                *lo |= 1u64 << a.0;
            } else {
                extra.push(*a);
            }
        }
        Value::AtomSet(mask) => {
            *lo |= *mask;
        }
        Value::Set(items) | Value::Seq(items) => {
            for item in items.iter() {
                collect_atoms(item, lo, extra);
            }
        }
        Value::Record(fields) => {
            for (_, v) in fields.iter() {
                collect_atoms(v, lo, extra);
            }
        }
        Value::AtomFunc(entries) => {
            for (k, v) in entries.iter() {
                if k.0 < 64 {
                    *lo |= 1u64 << k.0;
                } else {
                    extra.push(*k);
                }
                collect_atoms(v, lo, extra);
            }
        }
        Value::Func(entries) => {
            for (k, v) in entries.iter() {
                collect_atoms(k, lo, extra);
                collect_atoms(v, lo, extra);
            }
        }
        Value::LazySet(lazy) => {
            collect_atoms_lazy(lazy, lo, extra);
        }
        Value::LazyFunc(lf) => {
            collect_atoms(lf.eval.domain(), lo, extra);
            let mut lazy_extra = Vec::new();
            lf.eval.collect_atoms(&mut lazy_extra);
            for a in lazy_extra {
                if a.0 < 64 {
                    *lo |= 1u64 << a.0;
                } else {
                    extra.push(a);
                }
            }
            for (k, v) in lf.overrides.iter() {
                collect_atoms(k, lo, extra);
                collect_atoms(v, lo, extra);
            }
            for (k, v) in lf.cache.snapshot_cached() {
                collect_atoms(&k, lo, extra);
                collect_atoms(&v, lo, extra);
            }
        }
    }
}

fn collect_atoms_lazy(lazy: &eistla_ir::LazySet, lo: &mut u64, extra: &mut Vec<AtomId>) {
    use eistla_ir::LazySet;
    match lazy {
        LazySet::Builtin(_) => {}
        LazySet::FuncSet { domain, codomain } => {
            collect_atoms(domain, lo, extra);
            collect_atoms(codomain, lo, extra);
        }
        LazySet::RecordSet(fields) => {
            for (_, v) in fields.iter() {
                collect_atoms(v, lo, extra);
            }
        }
        LazySet::Subset(s) | LazySet::Seq(s) => {
            collect_atoms(s, lo, extra);
        }
        LazySet::Union(parts)
        | LazySet::Intersect(parts)
        | LazySet::Cross(parts)
        | LazySet::Unnorm { items: parts, .. } => {
            for p in parts.iter() {
                collect_atoms(p, lo, extra);
            }
        }
        LazySet::Diff(l, r) => {
            collect_atoms(l, lo, extra);
            collect_atoms(r, lo, extra);
        }
        LazySet::SetPred { base, pred } => {
            collect_atoms(base, lo, extra);
            let mut pred_extra = Vec::new();
            pred.collect_atoms(&mut pred_extra);
            for a in pred_extra {
                if a.0 < 64 {
                    *lo |= 1u64 << a.0;
                } else {
                    extra.push(a);
                }
            }
        }
    }
}
