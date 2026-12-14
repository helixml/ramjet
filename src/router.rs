use std::{
    cmp::Ordering,
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use lru::LruCache;
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{Map, Value};
use url::Url;

use crate::{
    affinity_horizon::{
        AffinityHorizonConfig, AffinityHorizonMode, AffinityHorizonObservation,
        AffinityHorizonOutcome, FillHorizon, HorizonEstimator, L3Horizon, Locality,
    },
    config::{
        Affinity, AffinityBasis, ColdPicker, RoutePolicy, SaturationBottleneck, SaturationConfig,
        SpeculationProfile, SpeculationRouteMode,
    },
    latency_model::{AdaptiveCostMode, AdaptivePenalties},
};

/// Optional routing extensions introduced beyond the base `RouterConfig`
/// contract. Defaults preserve legacy linear, binary-warmup, least-load
/// behavior identically.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterExtensions {
    pub route_policy: RoutePolicy,
    pub saturation: SaturationConfig,
    pub cold_picker: ColdPicker,
    pub warmup_ramp_load_units: usize,
    pub adaptive_cost_mode: AdaptiveCostMode,
}

impl Default for RouterExtensions {
    fn default() -> Self {
        Self {
            route_policy: RoutePolicy::Linear,
            saturation: SaturationConfig::default(),
            cold_picker: ColdPicker::LeastLoad,
            warmup_ramp_load_units: 8,
            adaptive_cost_mode: AdaptiveCostMode::Off,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SaturationOutcome {
    Off,
    Sticky,
    SaturatedSpillover,
    Cold,
}

impl SaturationOutcome {
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::Sticky,
        Self::SaturatedSpillover,
        Self::Cold,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Sticky => "sticky",
            Self::SaturatedSpillover => "saturated_spillover",
            Self::Cold => "cold",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum P2cOutcome {
    Off,
    SkippedWarm,
    SkippedSmallFleet,
    Selected,
}

impl P2cOutcome {
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::SkippedWarm,
        Self::SkippedSmallFleet,
        Self::Selected,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::SkippedWarm => "skipped_warm",
            Self::SkippedSmallFleet => "skipped_small_fleet",
            Self::Selected => "selected",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdaptiveCostOutcome {
    Off,
    Unchanged,
    WouldMove,
    Moved,
}

impl AdaptiveCostOutcome {
    pub const ALL: [Self; 4] = [Self::Off, Self::Unchanged, Self::WouldMove, Self::Moved];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Unchanged => "unchanged",
            Self::WouldMove => "would_move",
            Self::Moved => "moved",
        }
    }
}

/// Telemetry summary of the extended routing stages on one request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouteExtras {
    pub saturation: SaturationOutcome,
    pub p2c: P2cOutcome,
    pub adaptive_cost: AdaptiveCostOutcome,
    /// Estimated uncached prefill tokens for the chosen primary candidate.
    pub estimated_prefill_tokens: usize,
}

impl Default for RouteExtras {
    fn default() -> Self {
        Self {
            saturation: SaturationOutcome::Off,
            p2c: P2cOutcome::Off,
            adaptive_cost: AdaptiveCostOutcome::Off,
            estimated_prefill_tokens: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RouterConfig {
    pub upstreams: Vec<Url>,
    pub alpha: f64,
    pub chunk_bytes: usize,
    pub max_prefix_bytes: usize,
    pub max_overlap_blocks: usize,
    pub index_capacity: usize,
    pub load_unit_bytes: usize,
    pub max_load_units: usize,
    pub projected_load: bool,
    pub speculation_mode: SpeculationRouteMode,
    pub speculation_profiles: Vec<SpeculationProfile>,
    pub affinity: Affinity,
    pub affinity_horizon: AffinityHorizonConfig,
    /// What a candidate's cached prefix is scored against; see `AffinityBasis`.
    pub affinity_basis: AffinityBasis,
    /// Peer group per upstream for the marginal basis: replicas that can serve
    /// the same requests (same API profile and served model). Empty means one
    /// group, which is exact for single-model deployments.
    pub affinity_groups: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SpeculationPreference {
    Neutral,
    Standard,
    Mtp,
}

impl SpeculationPreference {
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Standard => "standard",
            Self::Mtp => "mtp",
        }
    }

    const fn matches(self, profile: SpeculationProfile) -> bool {
        matches!(
            (self, profile),
            (Self::Standard, SpeculationProfile::Standard) | (Self::Mtp, SpeculationProfile::Mtp)
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SpeculationRouteOutcome {
    Off,
    Neutral,
    Match,
    WouldMove,
    Moved,
    ScoreBlocked,
    Unavailable,
}

impl SpeculationRouteOutcome {
    pub(crate) const ALL: [Self; 7] = [
        Self::Off,
        Self::Neutral,
        Self::Match,
        Self::WouldMove,
        Self::Moved,
        Self::ScoreBlocked,
        Self::Unavailable,
    ];

    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Neutral => "neutral",
            Self::Match => "match",
            Self::WouldMove => "would_move",
            Self::Moved => "moved",
            Self::ScoreBlocked => "score_blocked",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SpeculationRouteObservation {
    pub(crate) preference: SpeculationPreference,
    pub(crate) outcome: SpeculationRouteOutcome,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RequestLoadEstimator {
    chunk_bytes: usize,
    load_unit_bytes: usize,
    max_load_units: usize,
}

impl RequestLoadEstimator {
    pub(crate) fn new(chunk_bytes: usize, load_unit_bytes: usize, max_load_units: usize) -> Self {
        assert!(chunk_bytes > 0, "route chunk size must be positive");
        assert!(load_unit_bytes > 0, "route load unit must be positive");
        assert!(max_load_units > 0, "maximum route load must be positive");
        Self {
            chunk_bytes,
            load_unit_bytes,
            max_load_units,
        }
    }

    pub(crate) fn from_router_config(config: &RouterConfig) -> Self {
        Self::new(
            config.chunk_bytes,
            config.load_unit_bytes,
            config.max_load_units,
        )
    }

    pub(crate) fn estimate_blocks(self, body_bytes: usize, overlap_blocks: usize) -> usize {
        self.estimate_reusable_bytes(body_bytes, overlap_blocks.saturating_mul(self.chunk_bytes))
    }

    pub(crate) fn estimate_exact_tokens(
        self,
        body_bytes: usize,
        overlap_tokens: usize,
        prompt_tokens: usize,
    ) -> Option<usize> {
        if prompt_tokens == 0 || overlap_tokens > prompt_tokens {
            return None;
        }
        let reusable =
            (body_bytes as u128).saturating_mul(overlap_tokens as u128) / (prompt_tokens as u128);
        Some(
            self.estimate_reusable_bytes(
                body_bytes,
                usize::try_from(reusable).unwrap_or(usize::MAX),
            ),
        )
    }

    fn estimate_reusable_bytes(self, body_bytes: usize, reusable_bytes: usize) -> usize {
        body_bytes
            .saturating_sub(reusable_bytes)
            .div_ceil(self.load_unit_bytes)
            .max(1)
            .min(self.max_load_units)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub candidates: Vec<usize>,
    pub candidate_state: Vec<CandidateState>,
    pub overlap_blocks: usize,
    pub total_blocks: usize,
    pub affinity_blocks: usize,
    pub load_units: usize,
    pub rotation: usize,
    pub outcome: Outcome,
}

impl Decision {
    /// Restricts this request to the upstreams that own its selected model.
    ///
    /// Candidate state retains full upstream cardinality because exact-route
    /// diagnostics bind to one inventory per configured upstream. Ineligible
    /// replicas are made non-serving and moved behind the eligible score set;
    /// the dispatch order itself contains only eligible replicas, so neither
    /// ordinary routing nor fail-open can cross a model boundary.
    pub(crate) fn restrict_to(&mut self, eligible: &[bool]) -> bool {
        if eligible.len() != self.candidate_state.len()
            || self
                .candidate_state
                .iter()
                .any(|candidate| candidate.index >= eligible.len())
        {
            return false;
        }
        self.candidates
            .retain(|candidate| eligible.get(*candidate).copied().unwrap_or(false));
        if self.candidates.is_empty() {
            return false;
        }
        for candidate in &mut self.candidate_state {
            candidate.healthy &= eligible[candidate.index];
        }
        self.candidate_state
            .sort_by_key(|candidate| !eligible[candidate.index]);
        for (rank, candidate) in self.candidate_state.iter_mut().enumerate() {
            candidate.rank = rank;
        }
        let selected = self.candidates[0];
        let winner = self
            .candidate_state
            .iter()
            .find(|candidate| candidate.index == selected)
            .expect("eligible candidate state must exist");
        self.overlap_blocks = winner.overlap_blocks;
        self.affinity_blocks = winner.affinity_blocks;
        self.load_units = winner.request_load_units;
        self.refresh_scored_outcome();
        true
    }

    /// Re-derives a score-based outcome after the candidate set shrank, so a
    /// restriction cannot leave `overlap` on a winner with no overlap, or
    /// `single` off a sole remaining candidate. Authority outcomes (exact,
    /// state) are left alone. Candidate state carries no weighted score, so
    /// `load` versus `rr` compares the score inputs instead.
    fn refresh_scored_outcome(&mut self) {
        if !matches!(
            self.outcome,
            Outcome::Overlap | Outcome::Load | Outcome::RoundRobin | Outcome::Single
        ) {
            return;
        }
        let retained = self
            .candidate_state
            .iter()
            .filter(|state| self.candidates.contains(&state.index))
            .collect::<Vec<_>>();
        let Some(winner) = retained.first() else {
            return;
        };
        let inputs = |state: &CandidateState| {
            (
                state.healthy,
                state.affinity_blocks,
                state.load_units,
                state.request_load_units,
            )
        };
        self.outcome = if self.candidates.len() == 1 {
            Outcome::Single
        } else if winner.overlap_blocks > 0 {
            Outcome::Overlap
        } else if retained
            .iter()
            .skip(1)
            .any(|state| inputs(state) != inputs(winner))
        {
            Outcome::Load
        } else {
            Outcome::RoundRobin
        };
    }

    /// Promote a state-owning upstream without bypassing the router's serving
    /// health decision. Stateful decision services cannot execute a saved
    /// document branch on an arbitrary replica, so this authority is stronger
    /// than ordinary prefix affinity once the owner has been observed.
    pub(crate) fn prefer_upstream(&mut self, upstream: usize) -> bool {
        if !self.promote(upstream) {
            return false;
        }
        self.outcome = Outcome::StateAffinity;
        true
    }

    /// Moves a serving candidate to the front and refreshes score-based outcomes.
    pub(crate) fn promote(&mut self, upstream: usize) -> bool {
        let Some(candidate_position) = self
            .candidates
            .iter()
            .position(|candidate| *candidate == upstream)
        else {
            return false;
        };
        let Some(state_position) = self
            .candidate_state
            .iter()
            .position(|state| state.index == upstream && state.healthy)
        else {
            return false;
        };
        // Rotate rather than swap: swapping would demote the router's best
        // replica to the promoted one's old rank, possibly past the retry
        // budget, while every other fallback keeps its scored order here.
        let promoted = self.candidates.remove(candidate_position);
        self.candidates.insert(0, promoted);
        let promoted = self.candidate_state.remove(state_position);
        self.candidate_state.insert(0, promoted);
        for (rank, state) in self.candidate_state.iter_mut().enumerate() {
            state.rank = rank;
        }
        let selected = &self.candidate_state[0];
        self.overlap_blocks = selected.overlap_blocks;
        self.affinity_blocks = selected.affinity_blocks;
        self.load_units = selected.request_load_units;
        self.refresh_scored_outcome();
        true
    }

    /// Preserve a bounded decode reservation after any exact-prefix
    /// recomputation has adjusted candidate-specific prefill work.
    pub(crate) fn apply_request_load_floor(&mut self, load_floor: usize) {
        let load_floor = load_floor.max(1);
        for candidate in &mut self.candidate_state {
            candidate.request_load_units = candidate.request_load_units.max(load_floor);
        }
        if let Some(&selected) = self.candidates.first()
            && let Some(candidate) = self
                .candidate_state
                .iter()
                .find(|candidate| candidate.index == selected)
        {
            self.load_units = candidate.request_load_units;
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    Overlap,
    Load,
    RoundRobin,
    Single,
    Exact,
    StateAffinity,
}

impl Outcome {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Overlap => "overlap",
            Self::Load => "load",
            Self::RoundRobin => "rr",
            Self::Single => "single",
            Self::Exact => "exact",
            Self::StateAffinity => "state",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CandidateState {
    #[serde(rename = "upstream")]
    pub index: usize,
    pub rank: usize,
    pub overlap_blocks: usize,
    pub affinity_blocks: usize,
    pub load_units: usize,
    pub request_load_units: usize,
    pub healthy: bool,
    /// Served leading blocks older than this replica's eviction horizon.
    /// `overlap_blocks` already excludes them when the horizon is enforced.
    pub stale_blocks: usize,
    /// Eviction horizon applied to this candidate; `None` is unbounded.
    pub horizon_ms: Option<u64>,
    /// Run-length `[blocks, age_ms]` of the served chain, freshest first,
    /// so offline replay can re-score any horizon.
    pub overlap_ages_ms: Vec<[u64; 2]>,
}

struct UpstreamState {
    /// Fingerprint to the instant its last successful response completed.
    lru: LruCache<u64, Instant>,
    horizon: HorizonEstimator,
    /// Optional L3 `NVMe` fill horizon; blocks evicted from L1 but still inside
    /// L3 earn discounted affinity credit.
    l3_horizon: Option<FillHorizon>,
    inflight: usize,
    load: usize,
    /// Uncapped estimated uncached prefill tokens currently in flight.
    /// Released at the first generated streaming token (or on completion).
    prefill_tokens_inflight: usize,
    healthy: bool,
    /// Withheld from routing by the idle-drain policy. Kept separate from
    /// `healthy` so a parked replica is never confused with a failing one:
    /// `upstream_up` continues to report reachability, and only the dedicated
    /// drain gauges explain why an available replica is not receiving traffic.
    drained: bool,
}

impl UpstreamState {
    /// Whether this replica may receive new requests. Both conditions are
    /// checked everywhere routing admits work, so a drain cannot be bypassed by
    /// a path that only consulted health.
    fn serving(&self) -> bool {
        self.healthy && !self.drained
    }
}

struct Inner {
    states: Vec<UpstreamState>,
    rr: usize,
    /// Fast xorshift64 PRNG state for Power-of-Two Choices sampling.
    rng: u64,
}

impl Inner {
    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }
}

#[derive(Clone, Debug)]
struct Score {
    index: usize,
    /// Overlap the policy scored with: horizon-fresh under enforce, raw
    /// otherwise.
    overlap: usize,
    affinity: usize,
    load: usize,
    request_load: usize,
    /// Estimated uncached prefill tokens this request would add to this candidate.
    request_prefill_tokens: usize,
    /// Whether this candidate qualifies as warm and unsaturated under
    /// `StickyUntilSaturated`.
    sticky_eligible: bool,
    weighted: f64,
    healthy: bool,
    stale: usize,
    horizon_ms: Option<u64>,
    ages: Vec<[u64; 2]>,
}

/// Least and greatest overlap among the serving replicas of one peer group.
/// A group with no serving member falls back to the members the proxy may
/// still fail open onto, so fail-open scoring keeps its affinity; a group
/// with neither reports zero for both.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PeerOverlap {
    pub(crate) floor: usize,
    pub(crate) lead: usize,
}

/// One pass per membership tier, so scoring stays linear in the upstream
/// count. `serving` and `fail_open` are per-upstream masks.
fn peer_overlaps(
    serving: &[bool],
    fail_open: &[bool],
    overlaps: &[usize],
    groups: &[usize],
) -> Vec<PeerOverlap> {
    let group = |index: usize| groups.get(index).copied().unwrap_or(0);
    let gather = |members: &[bool]| {
        let mut per_group: Vec<Option<PeerOverlap>> = Vec::new();
        for (index, (&member, &overlap)) in members.iter().zip(overlaps).enumerate() {
            if !member {
                continue;
            }
            let key = group(index);
            if per_group.len() <= key {
                per_group.resize(key + 1, None);
            }
            per_group[key] = Some(per_group[key].map_or(
                PeerOverlap {
                    floor: overlap,
                    lead: overlap,
                },
                |known| PeerOverlap {
                    floor: known.floor.min(overlap),
                    lead: known.lead.max(overlap),
                },
            ));
        }
        per_group
    };
    let serving = gather(serving);
    let fail_open = gather(fail_open);
    (0..overlaps.len())
        .map(|index| {
            let key = group(index);
            serving
                .get(key)
                .copied()
                .flatten()
                .or_else(|| fail_open.get(key).copied().flatten())
                .unwrap_or_default()
        })
        .collect()
}

/// Affinity credited to one candidate, bounded by `cap`.
///
/// `Marginal` credits overlap above the least-warm serving peer, so a prefix
/// every peer already caches (a shared system prompt) no longer saturates the
/// cap and hides the session history beyond it. That floor is only useful
/// while every peer holds the shared prefix: one cold replica in a larger
/// fleet makes it zero. `Relative` measures from the warmest serving peer
/// instead, which no cold replica can move.
///
/// While the whole group spans at most `cap` blocks (always true for two
/// replicas, where the trailing one is the floor), a candidate is credited the
/// leader's capped overlap minus how far it trails the leader, so the
/// difference between any two candidates is exactly what the lesser would
/// recompute. When a cold replica widens the spread beyond `cap`, the leader
/// still receives `lead.min(cap)` and the coldest peer receives `0`, while
/// trailing warm peers keep exact deficit separation near the leader
/// (`leader_credit - (lead - overlap)`) floored by a proportional warm-above-
/// floor share bounded strictly below the leader (`<= cap / 2`). A strictly
/// trailing peer therefore never ties the leader, trailing separation is
/// preserved even when a cold replica joins the fleet, and a warm peer that
/// trails the leader by a full cap still outranks a cold one.
pub(crate) fn credited_affinity(
    basis: AffinityBasis,
    overlap: usize,
    peers: PeerOverlap,
    cap: usize,
) -> usize {
    match basis {
        AffinityBasis::Absolute => overlap.min(cap),
        AffinityBasis::Marginal => overlap.saturating_sub(peers.floor).min(cap),
        AffinityBasis::Relative => {
            let lead = peers.lead.max(overlap);
            let floor = peers.floor.min(overlap);
            let spread = lead - floor;
            let leader_credit = lead.min(cap);
            if spread <= cap {
                leader_credit.saturating_sub(lead - overlap)
            } else if overlap == lead {
                leader_credit
            } else if overlap == floor {
                0
            } else {
                let from_leader = leader_credit.saturating_sub(lead - overlap);
                let warm_cap = cap / 2;
                let from_floor = usize::try_from(
                    (warm_cap as u128 * (overlap - floor) as u128).div_ceil(spread as u128),
                )
                .unwrap_or(warm_cap)
                .min(warm_cap);
                from_leader
                    .max(from_floor)
                    .min(leader_credit.saturating_sub(1))
            }
        }
    }
}

fn compare_scores(
    left: &Score,
    right: &Score,
    rotation: usize,
    candidate_count: usize,
    preference: SpeculationPreference,
    profiles: &[SpeculationProfile],
    profile_tie_break: bool,
) -> Ordering {
    right
        .healthy
        .cmp(&left.healthy)
        .then_with(|| {
            right
                .weighted
                .partial_cmp(&left.weighted)
                .unwrap_or(Ordering::Equal)
        })
        .then_with(|| right.overlap.cmp(&left.overlap))
        .then_with(|| {
            if profile_tie_break {
                preference
                    .matches(profiles[right.index])
                    .cmp(&preference.matches(profiles[left.index]))
            } else {
                Ordering::Equal
            }
        })
        .then_with(|| {
            ((left.index + rotation) % candidate_count)
                .cmp(&((right.index + rotation) % candidate_count))
        })
}

fn speculation_route_outcome(
    scores: &[Score],
    mode: SpeculationRouteMode,
    profiles: &[SpeculationProfile],
    preference: SpeculationPreference,
) -> SpeculationRouteOutcome {
    if mode == SpeculationRouteMode::Off {
        return SpeculationRouteOutcome::Off;
    }
    if preference == SpeculationPreference::Neutral {
        return SpeculationRouteOutcome::Neutral;
    }
    let baseline = &scores[0];
    if preference.matches(profiles[baseline.index]) {
        return SpeculationRouteOutcome::Match;
    }
    let preferred_available = scores
        .iter()
        .any(|score| score.healthy && preference.matches(profiles[score.index]));
    if !preferred_available {
        return SpeculationRouteOutcome::Unavailable;
    }
    #[allow(clippy::float_cmp)] // Tie-only routing mirrors the established score policy.
    let preferred_tied = scores.iter().any(|score| {
        score.healthy
            && preference.matches(profiles[score.index])
            && score.weighted == baseline.weighted
            && score.overlap == baseline.overlap
    });
    if !preferred_tied {
        return SpeculationRouteOutcome::ScoreBlocked;
    }
    match mode {
        SpeculationRouteMode::Shadow => SpeculationRouteOutcome::WouldMove,
        SpeculationRouteMode::Prefer => SpeculationRouteOutcome::Moved,
        SpeculationRouteMode::Off => unreachable!("off mode returned above"),
    }
}

/// `scores` are the eligible candidates in dispatch order and decide the
/// outcome; `ineligible` follow them only so candidate state keeps one entry
/// per configured upstream.
fn decision_from_scores(
    scores: &[Score],
    ineligible: &[Score],
    total_blocks: usize,
    rotation: usize,
) -> Decision {
    let winner = &scores[0];
    #[allow(clippy::float_cmp)] // Exact equality is the established routing policy.
    let scores_differ = scores
        .iter()
        .skip(1)
        .any(|score| score.weighted != winner.weighted);
    let outcome = if scores.len() == 1 {
        Outcome::Single
    } else if winner.overlap > 0 {
        Outcome::Overlap
    } else if scores_differ {
        Outcome::Load
    } else {
        Outcome::RoundRobin
    };
    let candidate_state = scores
        .iter()
        .chain(ineligible)
        .enumerate()
        .map(|(rank, score)| CandidateState {
            index: score.index,
            rank,
            overlap_blocks: score.overlap,
            affinity_blocks: score.affinity,
            load_units: score.load,
            request_load_units: score.request_load,
            healthy: score.healthy,
            stale_blocks: score.stale,
            horizon_ms: score.horizon_ms,
            overlap_ages_ms: score.ages.clone(),
        })
        .collect();
    Decision {
        candidates: scores
            .iter()
            .chain(ineligible)
            .map(|score| score.index)
            .collect(),
        candidate_state,
        overlap_blocks: winner.overlap,
        total_blocks,
        affinity_blocks: winner.affinity,
        load_units: winner.request_load,
        rotation,
        outcome,
    }
}

pub struct Router {
    config: RouterConfig,
    extensions: RouterExtensions,
    load_estimator: RequestLoadEstimator,
    inner: Mutex<Inner>,
}

impl Router {
    /// Creates a router with one bounded cache index per upstream.
    ///
    /// # Panics
    ///
    /// Panics if there are no upstreams or the configured index capacity is zero.
    #[must_use]
    pub fn new(config: RouterConfig) -> Self {
        Self::with_extensions(config, RouterExtensions::default())
    }

    /// Creates a router with explicit extended routing policies (saturation
    /// spillover, P2C cold picker, gradual warmup ramp, and adaptive cost).
    ///
    /// # Panics
    ///
    /// Panics if there are no upstreams or the configured index capacity is zero.
    #[must_use]
    pub fn with_extensions(config: RouterConfig, extensions: RouterExtensions) -> Self {
        assert!(!config.upstreams.is_empty(), "router needs an upstream");
        assert_eq!(
            config.speculation_profiles.len(),
            config.upstreams.len(),
            "router needs one speculation profile per upstream"
        );
        assert!(
            config.affinity_groups.is_empty()
                || config.affinity_groups.len() == config.upstreams.len(),
            "router needs no affinity groups or one per upstream"
        );
        let capacity = NonZeroUsize::new(config.index_capacity).expect("positive index capacity");
        let load_estimator = RequestLoadEstimator::from_router_config(&config);
        let l1_estimators = config.affinity_horizon.estimators(config.upstreams.len());
        let l3_estimators = config
            .affinity_horizon
            .l3_estimators(config.upstreams.len());
        let states = l1_estimators
            .into_iter()
            .zip(l3_estimators)
            .map(|(horizon, l3_horizon)| UpstreamState {
                lru: LruCache::new(capacity),
                horizon,
                l3_horizon,
                inflight: 0,
                load: 0,
                prefill_tokens_inflight: 0,
                healthy: true,
                drained: false,
            })
            .collect();
        Self {
            config,
            extensions,
            load_estimator,
            inner: Mutex::new(Inner {
                states,
                rr: 0,
                rng: 0x9e37_79b9_7f4a_7c15,
            }),
        }
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    #[must_use]
    pub fn extensions(&self) -> &RouterExtensions {
        &self.extensions
    }

    pub fn fingerprints(&self, body: &[u8]) -> Vec<u64> {
        let object = serde_json::from_slice::<Value>(body)
            .ok()
            .and_then(|value| match value {
                Value::Object(object) => Some(object),
                _ => None,
            });
        self.fingerprints_preparsed(body, object.as_ref())
    }

    pub fn route(&self, body: &[u8]) -> Decision {
        let fingerprints = self.fingerprints(body);
        self.route_eligible(
            body.len(),
            &fingerprints,
            1,
            SpeculationPreference::Neutral,
            &[],
            Instant::now(),
        )
        .0
    }

    /// Prepares fingerprints once and returns them with the decision so a
    /// successful proxy response can update the cache index without reparsing
    /// and rehashing a potentially multi-megabyte prompt.
    #[must_use]
    pub fn route_with_fingerprints(&self, body: &[u8]) -> (Decision, Vec<u64>) {
        let fingerprints = self.fingerprints(body);
        let decision = self
            .route_eligible(
                body.len(),
                &fingerprints,
                1,
                SpeculationPreference::Neutral,
                &[],
                Instant::now(),
            )
            .0;
        (decision, fingerprints)
    }

    pub(crate) fn fingerprints_preparsed(
        &self,
        body: &[u8],
        object: Option<&Map<String, Value>>,
    ) -> Vec<u64> {
        self.fingerprints_preparsed_with_salt(body, object, None)
    }

    /// Computes chain fingerprints optionally seeded by an opaque tenant salt
    /// so different principals never share prefix routing affinity.
    pub(crate) fn fingerprints_preparsed_with_salt(
        &self,
        body: &[u8],
        object: Option<&Map<String, Value>>,
        salt: Option<&[u8]>,
    ) -> Vec<u64> {
        let seed = salt.map_or(0_u64, fnv1a_salt_seed);
        chain_fingerprints_seeded(
            &canonical_prompt(body, object, self.config.max_prefix_bytes),
            self.config.chunk_bytes,
            seed,
        )
    }

    pub(crate) fn route_prepared(&self, body_bytes: usize, fingerprints: &[u64]) -> Decision {
        self.route_prepared_at(body_bytes, fingerprints, Instant::now())
    }

    /// Routes at an explicit instant so tests can age the served index
    /// deterministically. Production paths pass `Instant::now()`.
    pub(crate) fn route_prepared_at(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        now: Instant,
    ) -> Decision {
        self.route_eligible(
            body_bytes,
            fingerprints,
            1,
            SpeculationPreference::Neutral,
            &[],
            now,
        )
        .0
    }

    /// Like [`Self::route_prepared_at`], returning the horizon observation.
    #[cfg(test)]
    pub(crate) fn route_prepared_observed_at(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        now: Instant,
    ) -> (Decision, AffinityHorizonObservation) {
        let (decision, _, horizon) = self.route_eligible(
            body_bytes,
            fingerprints,
            1,
            SpeculationPreference::Neutral,
            &[],
            now,
        );
        (decision, horizon)
    }

    #[cfg(test)]
    pub(crate) fn route_prepared_with_load_floor(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        load_floor: usize,
    ) -> Decision {
        self.route_eligible(
            body_bytes,
            fingerprints,
            load_floor,
            SpeculationPreference::Neutral,
            &[],
            Instant::now(),
        )
        .0
    }

    #[cfg(test)]
    pub(crate) fn route_prepared_profiled(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        preference: SpeculationPreference,
    ) -> (Decision, SpeculationRouteObservation) {
        let (decision, speculation, _) = self.route_prepared_profiled_with_load_floor(
            body_bytes,
            fingerprints,
            1,
            preference,
            &[],
        );
        (decision, speculation)
    }

    /// Routes over the `eligible` upstreams (model and API profile owners).
    ///
    /// Ineligible replicas still get candidate state, behind every eligible
    /// one and marked non-serving, but nothing that describes the decision is
    /// computed from them: the speculation baseline, the horizon observation,
    /// the outcome, and the peer group a basis is measured against. A mask of
    /// the wrong length, or one with no eligible upstream, admits every one.
    #[cfg(test)]
    pub(crate) fn route_prepared_profiled_with_load_floor(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        load_floor: usize,
        preference: SpeculationPreference,
        eligible: &[bool],
    ) -> (
        Decision,
        SpeculationRouteObservation,
        AffinityHorizonObservation,
    ) {
        self.route_eligible(
            body_bytes,
            fingerprints,
            load_floor,
            preference,
            eligible,
            Instant::now(),
        )
    }

    #[allow(clippy::too_many_lines)] // One locked pass builds both scorings.
    pub(crate) fn route_eligible(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        load_floor: usize,
        preference: SpeculationPreference,
        eligible: &[bool],
        now: Instant,
    ) -> (
        Decision,
        SpeculationRouteObservation,
        AffinityHorizonObservation,
    ) {
        let (decision, spec, horizon, _) = self.route_eligible_with_runtime(
            body_bytes,
            fingerprints,
            load_floor,
            preference,
            eligible,
            &[],
            None,
            now,
        );
        (decision, spec, horizon)
    }

    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub(crate) fn route_eligible_with_runtime(
        &self,
        body_bytes: usize,
        fingerprints: &[u64],
        load_floor: usize,
        preference: SpeculationPreference,
        eligible: &[bool],
        ramp_fractions: &[f64],
        adaptive: Option<&AdaptivePenalties>,
        now: Instant,
    ) -> (
        Decision,
        SpeculationRouteObservation,
        AffinityHorizonObservation,
        RouteExtras,
    ) {
        let mut inner = self.inner.lock();
        inner.rr = inner.rr.wrapping_add(1);
        let rotation = inner.rr % inner.states.len();
        let rand_a = inner.next_rand();
        let rand_b = inner.next_rand();
        let eligible = if eligible.len() == inner.states.len() && eligible.contains(&true) {
            eligible.to_vec()
        } else {
            vec![true; inner.states.len()]
        };
        // Who the basis measures against: eligible serving replicas, or, when
        // none is serving, the eligible replicas fail-open may still use.
        let serving = inner
            .states
            .iter()
            .zip(&eligible)
            .map(|(state, &eligible)| eligible && state.serving())
            .collect::<Vec<_>>();
        let fail_open = inner
            .states
            .iter()
            .zip(&eligible)
            .map(|(state, &eligible)| eligible && !state.drained)
            .collect::<Vec<_>>();
        let horizon_mode = self.config.affinity_horizon.mode;
        let l3_weight = self.config.affinity_horizon.l3_affinity_weight;
        let localities = inner
            .states
            .iter()
            .zip(&eligible)
            .map(|(state, &is_eligible)| {
                if is_eligible && self.config.affinity == Affinity::Prefix {
                    let l3_h = match state.l3_horizon.as_ref() {
                        None => L3Horizon::Disabled,
                        Some(fill) => match fill.horizon(now) {
                            None => L3Horizon::Unbounded,
                            Some(d) => L3Horizon::Bounded(d),
                        },
                    };
                    Locality::walk_tiered(
                        fingerprints,
                        |fingerprint| state.lru.peek(fingerprint).copied(),
                        state.horizon.horizon(now),
                        l3_h,
                        now,
                    )
                } else {
                    Locality::default()
                }
            })
            .collect::<Vec<_>>();
        let cap = self.config.max_overlap_blocks;
        let est_prompt_tokens = estimate_prompt_tokens(body_bytes);
        let use_adaptive_enforce =
            self.extensions.adaptive_cost_mode == AdaptiveCostMode::Enforce && adaptive.is_some();
        let build_scores = |use_fresh: bool, apply_adaptive: bool| {
            let overlap_of = |locality: &Locality| {
                if use_fresh {
                    locality.effective_fresh_overlap(l3_weight)
                } else {
                    locality.raw_overlap
                }
            };
            let overlaps = localities.iter().map(overlap_of).collect::<Vec<_>>();
            let peers = match self.config.affinity_basis {
                AffinityBasis::Absolute => Vec::new(),
                AffinityBasis::Marginal | AffinityBasis::Relative => peer_overlaps(
                    &serving,
                    &fail_open,
                    &overlaps,
                    &self.config.affinity_groups,
                ),
            };
            inner
                .states
                .iter()
                .zip(&localities)
                .enumerate()
                .map(|(index, (state, locality))| {
                    let overlap = overlaps[index];
                    let affinity = credited_affinity(
                        self.config.affinity_basis,
                        overlap,
                        peers.get(index).copied().unwrap_or_default(),
                        cap,
                    );
                    let request_load = self
                        .load_estimator
                        .estimate_blocks(body_bytes, overlap)
                        .max(load_floor.clamp(1, self.config.max_load_units));
                    let additional_load = if self.config.projected_load {
                        request_load.saturating_sub(1)
                    } else {
                        0
                    };
                    let projected_load = state.load.saturating_add(additional_load);
                    let ramp_frac = ramp_fractions
                        .get(index)
                        .copied()
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                    let ramp_penalty = ramp_frac * (self.extensions.warmup_ramp_load_units as f64);

                    let hit_rate = if body_bytes == 0 {
                        0.0
                    } else {
                        ((overlap.saturating_mul(self.config.chunk_bytes)).min(body_bytes) as f64)
                            / (body_bytes as f64)
                    };
                    let request_prefill_tokens =
                        ((est_prompt_tokens as f64) * (1.0 - hit_rate)).round() as usize;

                    let (err_pen, lat_pen) = if apply_adaptive {
                        let err = adaptive
                            .and_then(|p| p.error_penalty.get(index).copied())
                            .unwrap_or(0.0);
                        let lat = adaptive
                            .and_then(|p| p.latency_penalty.get(index).copied())
                            .unwrap_or(0.0);
                        (err, lat)
                    } else {
                        (0.0, 0.0)
                    };

                    // Anti-thrashing guardrail (OpenAI): error penalty always applies
                    // so broken replicas shed traffic immediately; latency gradient
                    // penalty applies fully to cold/spillover candidates and is
                    // bounded below warm affinity so healthy sessions don't thrash.
                    let applied_lat_pen = if overlap == 0 {
                        lat_pen
                    } else {
                        lat_pen.min(0.5)
                    };

                    let (sticky_eligible, weighted) = match self.extensions.route_policy {
                        RoutePolicy::Linear => {
                            let effective_load =
                                projected_load as f64 + ramp_penalty + err_pen + applied_lat_pen;
                            (false, affinity as f64 - self.config.alpha * effective_load)
                        }
                        RoutePolicy::StickyUntilSaturated => {
                            let base_tau = self.extensions.saturation.tau_tokens(index);
                            // Newly admitted recovering replicas ramp their tau from 25% -> 100%.
                            let effective_tau = base_tau * (1.0 - 0.75 * ramp_frac);
                            let warm_enough = overlap > 0
                                && hit_rate >= self.extensions.saturation.affinity_threshold;
                            let unsaturated =
                                (state.prefill_tokens_inflight as f64) <= effective_tau;
                            // High error rate disqualifies stickiness so broken replicas shed load.
                            let error_disqualified = err_pen >= 2.0;
                            let sticky =
                                serving[index] && warm_enough && unsaturated && !error_disqualified;
                            let load_cost = match self.extensions.saturation.bottleneck {
                                SaturationBottleneck::Prefill => {
                                    let ramp_tokens = ramp_frac * base_tau * 0.5;
                                    let adaptive_tokens =
                                        (err_pen + applied_lat_pen) * (base_tau * 0.1).max(1_024.0);
                                    state.prefill_tokens_inflight as f64
                                        + request_prefill_tokens as f64
                                        + ramp_tokens
                                        + adaptive_tokens
                                }
                                SaturationBottleneck::Decode => {
                                    state.inflight as f64 + ramp_penalty + err_pen + applied_lat_pen
                                }
                            };
                            (sticky, -load_cost)
                        }
                    };

                    Score {
                        index,
                        overlap,
                        affinity,
                        load: state.load,
                        request_load,
                        request_prefill_tokens,
                        sticky_eligible,
                        weighted,
                        healthy: serving[index],
                        stale: locality.stale_blocks_weighted(l3_weight),
                        horizon_ms: locality.horizon_ms,
                        ages: locality.ages.clone(),
                    }
                })
                .collect::<Vec<_>>()
        };
        let policy = self.extensions.route_policy;
        // Eligible scores decide; ineligible ones only keep state cardinality.
        let split = |scores: Vec<Score>| -> (Vec<Score>, Vec<Score>) {
            scores.into_iter().partition(|score| eligible[score.index])
        };
        let candidate_count = localities.len();
        let sort = |scores: &mut Vec<Score>, profile_tie_break: bool| {
            let any_sticky = policy == RoutePolicy::StickyUntilSaturated
                && scores.iter().any(|score| score.sticky_eligible);
            scores.sort_by(|left, right| {
                let sticky_ord = if any_sticky {
                    right.sticky_eligible.cmp(&left.sticky_eligible)
                } else {
                    Ordering::Equal
                };
                sticky_ord.then_with(|| {
                    compare_scores(
                        left,
                        right,
                        rotation,
                        candidate_count,
                        preference,
                        &self.config.speculation_profiles,
                        profile_tie_break,
                    )
                })
            });
        };
        let enforce = horizon_mode == AffinityHorizonMode::Enforce;
        let (mut scores, mut ineligible) = split(build_scores(enforce, use_adaptive_enforce));
        sort(&mut scores, false);
        sort(&mut ineligible, false);

        // Observe-mode counterfactual for adaptive cost (GMSR/DLB + error cost).
        let adaptive_cost_outcome =
            if self.extensions.adaptive_cost_mode == AdaptiveCostMode::Off || adaptive.is_none() {
                AdaptiveCostOutcome::Off
            } else {
                let (mut baseline, _) = split(build_scores(enforce, !use_adaptive_enforce));
                sort(&mut baseline, false);
                if scores.first().map(|s| s.index) == baseline.first().map(|s| s.index) {
                    AdaptiveCostOutcome::Unchanged
                } else if use_adaptive_enforce {
                    AdaptiveCostOutcome::Moved
                } else {
                    AdaptiveCostOutcome::WouldMove
                }
            };

        let saturation_outcome = match policy {
            RoutePolicy::Linear => SaturationOutcome::Off,
            RoutePolicy::StickyUntilSaturated => {
                let any_sticky = scores.iter().any(|s| s.sticky_eligible);
                if any_sticky {
                    SaturationOutcome::Sticky
                } else if scores.iter().any(|s| {
                    s.healthy
                        && s.overlap > 0
                        && (body_bytes > 0
                            && ((s.overlap.saturating_mul(self.config.chunk_bytes)).min(body_bytes)
                                as f64)
                                / (body_bytes as f64)
                                >= self.extensions.saturation.affinity_threshold)
                }) {
                    SaturationOutcome::SaturatedSpillover
                } else {
                    SaturationOutcome::Cold
                }
            }
        };

        let horizon_observation = if horizon_mode == AffinityHorizonMode::Off {
            AffinityHorizonObservation::off()
        } else {
            let (mut alternative, _) = split(build_scores(!enforce, use_adaptive_enforce));
            sort(&mut alternative, false);
            let mut alternative_affinity = vec![0; candidate_count];
            for score in &alternative {
                alternative_affinity[score.index] = score.affinity;
            }
            let eligible_localities = || {
                localities
                    .iter()
                    .zip(&eligible)
                    .filter(|(_, eligible)| **eligible)
                    .map(|(locality, _)| locality)
            };
            // Trimmed when the horizon changed what any candidate is credited
            // under the configured basis, not only its capped raw overlap:
            // under marginal or relative scoring both overlaps can exceed the
            // cap while the credited difference to a peer still moves.
            let trimmed = scores
                .iter()
                .any(|score| score.affinity != alternative_affinity[score.index])
                || eligible_localities().any(|locality| {
                    locality.effective_fresh_overlap(l3_weight).min(cap)
                        < locality.raw_overlap.min(cap)
                });
            let outcome = if eligible_localities().all(|locality| locality.raw_overlap == 0) {
                AffinityHorizonOutcome::NoOverlap
            } else if scores[0].index != alternative[0].index {
                if enforce {
                    AffinityHorizonOutcome::Moved
                } else {
                    AffinityHorizonOutcome::WouldMove
                }
            } else if trimmed {
                AffinityHorizonOutcome::Trimmed
            } else {
                AffinityHorizonOutcome::Fresh
            };
            AffinityHorizonObservation {
                mode: horizon_mode.label(),
                source: self.config.affinity_horizon.source_label(),
                outcome: outcome.label(),
            }
        };
        let profile_outcome = speculation_route_outcome(
            &scores,
            self.config.speculation_mode,
            &self.config.speculation_profiles,
            preference,
        );
        let speculation_enforced = self.config.speculation_mode == SpeculationRouteMode::Prefer
            && matches!(
                profile_outcome,
                SpeculationRouteOutcome::Moved | SpeculationRouteOutcome::Match
            );
        if self.config.speculation_mode == SpeculationRouteMode::Prefer
            && profile_outcome == SpeculationRouteOutcome::Moved
        {
            sort(&mut scores, true);
        }

        // Power-of-Two Choices (P2C) for cold / saturation-spillover assignment
        // across >= 3 healthy eligible replicas. Runs after horizon and
        // speculation observations/re-sort so randomized picks neither
        // contaminate counterfactual telemetry nor get overwritten by Prefer.
        let p2c_outcome = match self.extensions.cold_picker {
            ColdPicker::LeastLoad => P2cOutcome::Off,
            ColdPicker::P2c => {
                let is_cold_or_spillover = scores.first().is_some_and(|s| {
                    s.overlap == 0 || saturation_outcome == SaturationOutcome::SaturatedSpillover
                });
                let preferred_profile = speculation_enforced.then(|| {
                    scores
                        .first()
                        .and_then(|s| self.config.speculation_profiles.get(s.index))
                        .copied()
                        .unwrap_or(SpeculationProfile::Standard)
                });
                let healthy_positions: Vec<usize> = scores
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        s.healthy
                            && preferred_profile.is_none_or(|wanted| {
                                self.config
                                    .speculation_profiles
                                    .get(s.index)
                                    .copied()
                                    .unwrap_or(SpeculationProfile::Standard)
                                    == wanted
                            })
                    })
                    .map(|(pos, _)| pos)
                    .collect();
                if !is_cold_or_spillover {
                    P2cOutcome::SkippedWarm
                } else if healthy_positions.len() < 3 {
                    P2cOutcome::SkippedSmallFleet
                } else {
                    let h = healthy_positions.len();
                    let a_idx = (rand_a as usize) % h;
                    let mut b_idx = (rand_b as usize) % (h - 1);
                    if b_idx >= a_idx {
                        b_idx += 1;
                    }
                    let pos_a = healthy_positions[a_idx];
                    let pos_b = healthy_positions[b_idx];
                    // Since `scores` is already sorted best-first, the smaller position
                    // has the better score (lower load / cost).
                    let winner_pos = pos_a.min(pos_b);
                    if winner_pos > 0 {
                        let winner = scores.remove(winner_pos);
                        scores.insert(0, winner);
                    }
                    P2cOutcome::Selected
                }
            }
        };
        let estimated_prefill_tokens = scores
            .first()
            .map_or(0, |score| score.request_prefill_tokens);
        let decision = decision_from_scores(&scores, &ineligible, fingerprints.len(), rotation);
        (
            decision,
            SpeculationRouteObservation {
                preference,
                outcome: profile_outcome,
            },
            horizon_observation,
            RouteExtras {
                saturation: saturation_outcome,
                p2c: p2c_outcome,
                adaptive_cost: adaptive_cost_outcome,
                estimated_prefill_tokens,
            },
        )
    }

    /// Records a served prefix without any fill accounting.
    pub fn observe(&self, upstream: usize, fingerprints: &[u64]) {
        self.observe_locked(upstream, fingerprints, None, None);
    }

    /// Records a completed response: the served prefix becomes fresh on this
    /// replica and `new_kv_tokens` (uncached prompt plus completion) advances
    /// its fill-model horizon.
    pub fn observe_served(
        &self,
        upstream: usize,
        fingerprints: &[u64],
        new_kv_tokens: Option<u64>,
    ) {
        self.observe_locked(upstream, fingerprints, new_kv_tokens, None);
    }

    #[cfg(test)]
    pub(crate) fn observe_at(
        &self,
        upstream: usize,
        fingerprints: &[u64],
        new_kv_tokens: Option<u64>,
        now: Instant,
    ) {
        self.observe_locked(upstream, fingerprints, new_kv_tokens, Some(now));
    }

    /// `at` of `None` reads the clock only once the router lock is held, so
    /// concurrent completions stamp the served index and the fill model in
    /// the order they apply. Reading it before locking let a later writer
    /// install an older instant over a fresher one.
    fn observe_locked(
        &self,
        upstream: usize,
        fingerprints: &[u64],
        new_kv_tokens: Option<u64>,
        at: Option<Instant>,
    ) {
        let mut inner = self.inner.lock();
        let now = at.unwrap_or_else(Instant::now);
        let Some(state) = inner.states.get_mut(upstream) else {
            return;
        };
        if let Some(tokens) = new_kv_tokens {
            state.horizon.record_fill(tokens, now);
            if let Some(l3) = state.l3_horizon.as_mut() {
                l3.record(tokens, now);
            }
        }
        for fingerprint in fingerprints {
            state.lru.push(*fingerprint, now);
        }
    }

    /// Drops blocks a replica is known to have evicted, unless something
    /// served them after `served_before` (a shared system prompt another
    /// request refreshed stays creditable).
    pub fn forget(&self, upstream: usize, fingerprints: &[u64], served_before: Option<Instant>) {
        let mut inner = self.inner.lock();
        let Some(state) = inner.states.get_mut(upstream) else {
            return;
        };
        for fingerprint in fingerprints {
            let evicted = match (state.lru.peek(fingerprint), served_before) {
                (Some(_), None) => true,
                (Some(seen), Some(before)) => *seen <= before,
                (None, _) => false,
            };
            if evicted {
                state.lru.pop(fingerprint);
            }
        }
    }

    /// Forgets every cached prefix and fill sample for a replica whose KV
    /// cache was discarded, e.g. by engine sleep. Without this a woken replica
    /// keeps attracting sessions for prefixes it no longer holds.
    pub fn invalidate_cache(&self, upstream: usize) {
        let mut inner = self.inner.lock();
        let Some(state) = inner.states.get_mut(upstream) else {
            return;
        };
        state.lru.clear();
        state.horizon.reset();
        if let Some(l3) = state.l3_horizon.as_mut() {
            l3.clear();
        }
    }

    /// Current eviction horizon per upstream; `None` is unbounded.
    #[must_use]
    pub fn affinity_horizons(&self) -> Vec<Option<Duration>> {
        let now = Instant::now();
        self.inner
            .lock()
            .states
            .iter()
            .map(|state| state.horizon.horizon(now))
            .collect()
    }

    pub fn acquire(self: &Arc<Self>, upstream: usize, units: usize) -> LoadGuard {
        let units = units.max(1);
        {
            let mut inner = self.inner.lock();
            if let Some(state) = inner.states.get_mut(upstream) {
                state.inflight += 1;
                state.load += units;
            }
        }
        LoadGuard {
            router: Arc::clone(self),
            upstream,
            units,
            prefill_tokens: 0,
            released: false,
        }
    }

    /// Atomically rechecks serving health while reserving load. This closes the
    /// route-to-dispatch window where a probe may have already fenced a replica.
    pub fn acquire_if_healthy(
        self: &Arc<Self>,
        upstream: usize,
        units: usize,
    ) -> Option<LoadGuard> {
        self.acquire_gated(upstream, units, true)
            .map(|(guard, _)| guard)
    }

    /// Reserves load on a replica that is currently marked unhealthy.
    ///
    /// This is the proxy's fail-open reservation, used only when no upstream is
    /// healthy at all. The idle-drain fence is still honoured: a parked replica
    /// may be stopped by the converging actor at any moment, so it must never
    /// receive traffic, whereas an unhealthy replica may merely be too busy to
    /// answer a probe and will still serve the request.
    pub fn acquire_failing_open(
        self: &Arc<Self>,
        upstream: usize,
        units: usize,
    ) -> Option<LoadGuard> {
        self.acquire_gated(upstream, units, false)
            .map(|(guard, _)| guard)
    }

    pub(crate) fn acquire_gated(
        self: &Arc<Self>,
        upstream: usize,
        units: usize,
        require_healthy: bool,
    ) -> Option<(LoadGuard, (usize, usize))> {
        self.acquire_gated_with_prefill(upstream, units, 0, require_healthy)
            .map(|(guard, (inflight, load, _))| (guard, (inflight, load)))
    }

    pub(crate) fn acquire_gated_with_prefill(
        self: &Arc<Self>,
        upstream: usize,
        units: usize,
        prefill_tokens: usize,
        require_healthy: bool,
    ) -> Option<(LoadGuard, (usize, usize, usize))> {
        let units = units.max(1);
        let counts = {
            let mut inner = self.inner.lock();
            let state = inner.states.get_mut(upstream)?;
            if state.drained || (require_healthy && !state.serving()) {
                return None;
            }
            state.inflight += 1;
            state.load += units;
            state.prefill_tokens_inflight =
                state.prefill_tokens_inflight.saturating_add(prefill_tokens);
            (state.inflight, state.load, state.prefill_tokens_inflight)
        };
        Some((
            LoadGuard {
                router: Arc::clone(self),
                upstream,
                units,
                prefill_tokens,
                released: false,
            },
            counts,
        ))
    }

    /// Snapshot of active inflight request counts across all upstreams.
    #[must_use]
    pub fn inflight_snapshot(&self) -> Vec<usize> {
        self.inner
            .lock()
            .states
            .iter()
            .map(|state| state.inflight)
            .collect()
    }

    /// Current uncapped uncached prefill tokens in flight on an upstream.
    #[must_use]
    pub fn prefill_tokens_inflight(&self, upstream: usize) -> usize {
        self.inner
            .lock()
            .states
            .get(upstream)
            .map_or(0, |state| state.prefill_tokens_inflight)
    }

    /// Estimate uncached prefill tokens for a given body length and block overlap.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn estimate_uncached_prefill_tokens(
        &self,
        body_bytes: usize,
        overlap_blocks: usize,
    ) -> usize {
        if body_bytes == 0 {
            return 0;
        }
        let est = estimate_prompt_tokens(body_bytes);
        let hit_rate = ((overlap_blocks.saturating_mul(self.config.chunk_bytes)).min(body_bytes)
            as f64)
            / (body_bytes as f64);
        ((est as f64) * (1.0 - hit_rate)).round() as usize
    }

    pub fn set_healthy(&self, upstream: usize, healthy: bool) {
        if let Some(state) = self.inner.lock().states.get_mut(upstream) {
            state.healthy = healthy;
        }
    }

    /// Withholds an upstream from routing without touching its health.
    ///
    /// Used by the idle-drain policy. Clearing the flag restores routing
    /// immediately; the replica still has to pass its own health probe before
    /// it is admitted, so resuming a container that has not finished starting
    /// cannot route traffic into it.
    pub fn set_drained(&self, upstream: usize, drained: bool) {
        if let Some(state) = self.inner.lock().states.get_mut(upstream) {
            state.drained = drained;
        }
    }

    /// Replaces every drain fence under one router lock. Used for topology
    /// membership changes where a partially published shape could otherwise
    /// dispatch into an engine while its peer is being reconfigured.
    pub fn set_drained_mask(&self, drained: &[bool]) -> bool {
        let mut inner = self.inner.lock();
        if inner.states.len() != drained.len() {
            return false;
        }
        for (state, drained) in inner.states.iter_mut().zip(drained) {
            state.drained = *drained;
        }
        true
    }

    /// Whether an upstream is currently withheld by the idle-drain policy.
    #[must_use]
    pub fn drained(&self, upstream: usize) -> bool {
        self.inner
            .lock()
            .states
            .get(upstream)
            .is_some_and(|state| state.drained)
    }

    /// Requests currently dispatched to an upstream, for drain observation.
    #[must_use]
    pub fn inflight(&self, upstream: usize) -> usize {
        self.inner
            .lock()
            .states
            .get(upstream)
            .map_or(0, |state| state.inflight)
    }

    pub fn state(&self, upstream: usize) -> Option<(usize, usize, usize, bool)> {
        self.inner
            .lock()
            .states
            .get(upstream)
            .map(|state| (state.inflight, state.load, state.lru.len(), state.healthy))
    }
}

pub struct LoadGuard {
    router: Arc<Router>,
    upstream: usize,
    units: usize,
    prefill_tokens: usize,
    released: bool,
}

impl LoadGuard {
    pub fn release(mut self) {
        self.do_release();
    }

    /// Reduce this request's reservation without releasing its inflight slot.
    ///
    /// The proxy uses this at the observed prefill/decode boundary. `DistServe`
    /// motivates accounting for TTFT/prefill and TPOT/decode independently:
    /// <https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>.
    /// Growing a reservation after dispatch is intentionally unsupported.
    pub fn reduce_to(&mut self, units: usize) -> bool {
        self.reduce_counts(units).is_some()
    }

    pub(crate) fn reduce_counts(&mut self, units: usize) -> Option<(usize, usize)> {
        self.reduce_counts_with_prefill(units)
            .map(|(inflight, load, _)| (inflight, load))
    }

    pub(crate) fn reduce_counts_with_prefill(
        &mut self,
        units: usize,
    ) -> Option<(usize, usize, usize)> {
        if self.released {
            return None;
        }
        let units = units.max(1);
        let release_load = self.units.saturating_sub(units);
        let release_prefill = self.prefill_tokens;
        if release_load == 0 && release_prefill == 0 {
            return None;
        }
        let mut inner = self.router.inner.lock();
        let state = inner.states.get_mut(self.upstream)?;
        state.load = state.load.saturating_sub(release_load);
        state.prefill_tokens_inflight = state
            .prefill_tokens_inflight
            .saturating_sub(release_prefill);
        if release_load > 0 {
            self.units = units;
        }
        self.prefill_tokens = 0;
        Some((state.inflight, state.load, state.prefill_tokens_inflight))
    }

    /// Release only the uncapped uncached prefill-token reservation at the
    /// first generated streaming token, without modifying legacy `load_units`.
    pub(crate) fn release_prefill_tokens(&mut self) -> Option<(usize, usize, usize)> {
        if self.released || self.prefill_tokens == 0 {
            return None;
        }
        let release_prefill = self.prefill_tokens;
        let mut inner = self.router.inner.lock();
        let state = inner.states.get_mut(self.upstream)?;
        state.prefill_tokens_inflight = state
            .prefill_tokens_inflight
            .saturating_sub(release_prefill);
        self.prefill_tokens = 0;
        Some((state.inflight, state.load, state.prefill_tokens_inflight))
    }

    pub(crate) fn do_release(&mut self) -> Option<(usize, usize)> {
        self.do_release_with_prefill()
            .map(|(inflight, load, _)| (inflight, load))
    }

    pub(crate) fn do_release_with_prefill(&mut self) -> Option<(usize, usize, usize)> {
        if self.released {
            return None;
        }
        self.released = true;
        let release_prefill = self.prefill_tokens;
        self.prefill_tokens = 0;
        self.router
            .inner
            .lock()
            .states
            .get_mut(self.upstream)
            .map(|state| {
                state.inflight = state.inflight.saturating_sub(1);
                state.load = state.load.saturating_sub(self.units);
                state.prefill_tokens_inflight = state
                    .prefill_tokens_inflight
                    .saturating_sub(release_prefill);
                (state.inflight, state.load, state.prefill_tokens_inflight)
            })
    }
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        self.do_release();
    }
}

struct LimitedVec {
    buf: Vec<u8>,
    limit: usize,
}

impl LimitedVec {
    fn new(limit: usize) -> Self {
        Self {
            buf: Vec::with_capacity(limit.min(64 << 10)),
            limit,
        }
    }
    fn full(&self) -> bool {
        self.buf.len() == self.limit
    }
    fn extend_from_slice(&mut self, bytes: &[u8]) {
        self.buf
            .extend_from_slice(&bytes[..bytes.len().min(self.limit - self.buf.len())]);
    }
    fn push(&mut self, byte: u8) {
        if !self.full() {
            self.buf.push(byte);
        }
    }
    fn json_string(&mut self, text: &str) {
        // Even unescaped text produces at least one output byte per input byte.
        let end = text.ceil_char_boundary((self.limit - self.buf.len()).min(text.len()));
        let _ = serde_json::to_writer(self, &text[..end]);
    }
}

impl std::io::Write for LimitedVec {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = bytes.len().min(self.limit - self.buf.len());
        self.buf.extend_from_slice(&bytes[..count]);
        Ok(count)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn canonical_prompt(body: &[u8], object: Option<&Map<String, Value>>, max_bytes: usize) -> Vec<u8> {
    let fallback = || body[..body.len().min(max_bytes)].to_vec();
    let Some(object) = object else {
        return fallback();
    };
    let present = |key: &str| object.get(key).is_some_and(|value| !value.is_null());
    let messages = match object.get("messages") {
        None | Some(Value::Null) => None,
        Some(Value::Array(messages)) => Some(messages),
        Some(_) => return fallback(),
    };
    if messages.is_none() && !present("system") {
        if present("input") || present("instructions") {
            return canonical_responses_prompt(object, max_bytes);
        }
        if present("prompt") {
            return canonical_completion_prompt(object, max_bytes);
        }
        return fallback();
    }
    let messages = messages.map(Vec::as_slice).unwrap_or_default();
    let mut output = LimitedVec::new(max_bytes);
    if let Some(system) = object.get("system").filter(|value| !value.is_null()) {
        output.extend_from_slice(b"message\0role\0\"system\"\0");
        append_field(&mut output, "content", Some(system));
    }
    let mut leading = 0;
    while !output.full()
        && let Some(Value::Object(message)) = messages.get(leading)
    {
        if !matches!(
            message.get("role").and_then(Value::as_str),
            Some("system" | "developer")
        ) {
            break;
        }
        append_message(&mut output, message);
        leading += 1;
    }
    for key in [
        "chat_template_kwargs",
        "enable_thinking",
        "preserve_thinking",
        "mm_processor_kwargs",
        "add_generation_prompt",
        "continue_final_message",
        "tools",
        "functions",
        "tool_choice",
        "function_call",
        "parallel_tool_calls",
        "reasoning_effort",
        "thinking",
        "response_format",
    ] {
        if output.full() {
            break;
        }
        append_field(&mut output, key, object.get(key));
    }
    for message in &messages[leading..] {
        if output.full() {
            break;
        }
        if let Value::Object(message) = message {
            append_message(&mut output, message);
        }
    }
    output.buf
}

/// `/v1/responses`: `instructions` render first as the system turn, then the
/// controls that shape the rendered prompt, then the `input` items in order.
/// Per-turn fields such as `previous_response_id`, `max_output_tokens`,
/// `stream`, `temperature` or `metadata` are excluded, and every value is
/// serialized with sorted keys, so neither they nor key order can move the
/// prefix.
fn canonical_responses_prompt(object: &Map<String, Value>, max_bytes: usize) -> Vec<u8> {
    let mut output = LimitedVec::new(max_bytes);
    output.extend_from_slice(b"responses\0");
    append_prompt_text(&mut output, "instructions", object.get("instructions"));
    for key in [
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "reasoning",
        "text",
        "chat_template_kwargs",
    ] {
        if output.full() {
            break;
        }
        append_field(&mut output, key, object.get(key));
    }
    match object.get("input") {
        Some(Value::Array(items)) => {
            for item in items {
                if output.full() {
                    break;
                }
                append_field(&mut output, "item", Some(item));
            }
        }
        input => append_prompt_text(&mut output, "input", input),
    }
    output.buf
}

/// `/v1/completions`: only the prompt itself, so sampling and streaming
/// options anywhere in the body cannot move the prefix.
fn canonical_completion_prompt(object: &Map<String, Value>, max_bytes: usize) -> Vec<u8> {
    let mut output = LimitedVec::new(max_bytes);
    output.extend_from_slice(b"completion\0");
    append_prompt_text(&mut output, "prompt", object.get("prompt"));
    output.buf
}

/// A string is appended as its raw bytes, so a prompt that grows by appending
/// keeps every earlier block; anything else is canonical JSON.
fn append_prompt_text(output: &mut LimitedVec, key: &str, value: Option<&Value>) {
    if output.full() {
        return;
    }
    match value {
        Some(Value::String(text)) => {
            output.extend_from_slice(key.as_bytes());
            output.push(0);
            output.extend_from_slice(text.as_bytes());
            output.push(0);
        }
        value => append_field(output, key, value),
    }
}

fn append_message(output: &mut LimitedVec, message: &Map<String, Value>) {
    output.extend_from_slice(b"message\0");
    for key in [
        "role",
        "name",
        "content",
        "reasoning_content",
        "reasoning",
        "tool_calls",
        "function_call",
        "tool_call_id",
    ] {
        if output.full() {
            break;
        }
        append_field(output, key, message.get(key));
    }
}

fn append_field(output: &mut LimitedVec, key: &str, value: Option<&Value>) {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return;
    };
    output.extend_from_slice(key.as_bytes());
    output.push(0);
    append_canonical_json(output, value);
    output.push(0);
}

/// Serialize JSON with recursively sorted object keys. Fingerprints must not
/// depend on `serde_json`'s optional `preserve_order` feature, which transitive
/// tokenizer dependencies can enable for the entire crate graph.
fn append_canonical_json(output: &mut LimitedVec, value: &Value) {
    if output.full() {
        return;
    }
    match value {
        Value::Array(values) => {
            output.push(b'[');
            for (index, value) in values.iter().enumerate() {
                if output.full() {
                    break;
                }
                if index > 0 {
                    output.push(b',');
                }
                append_canonical_json(output, value);
            }
            output.push(b']');
        }
        Value::Object(object) => {
            output.push(b'{');
            if output.full() {
                return;
            }
            let mut keys = object.keys().collect::<Vec<_>>();
            keys.sort_unstable();
            for (index, key) in keys.into_iter().enumerate() {
                if output.full() {
                    break;
                }
                if index > 0 {
                    output.push(b',');
                }
                output.json_string(key);
                output.push(b':');
                append_canonical_json(output, &object[key]);
            }
            output.push(b'}');
        }
        Value::String(text) => output.json_string(text),
        _ => {
            let _ = serde_json::to_writer(output, value);
        }
    }
}

#[test]
fn canonical_prefix_matches_wire_goldens_at_every_cut() {
    for (input, expected) in [
        (r#"{"system":"é","messages":[{"role":"user","content":"x"}]}"#, b"message\0role\0\"system\"\0content\0\"\xc3\xa9\"\0message\0role\0\"user\"\0content\0\"x\"\0".as_slice()),
        (r#"{"input":[{"z":1,"a":[true,"x\n"]}]}"#, b"responses\0item\0{\"a\":[true,\"x\\n\"],\"z\":1}\0".as_slice()),
        (r#"{"prompt":"éx"}"#, b"completion\0prompt\0\xc3\xa9x\0".as_slice()),
    ] {
        let value: Value = serde_json::from_str(input).unwrap();
        for limit in 0..=expected.len()+1 {
            assert_eq!(canonical_prompt(input.as_bytes(), value.as_object(), limit), expected[..limit.min(expected.len())]);
        }
    }
}

#[must_use]
const fn estimate_prompt_tokens(body_bytes: usize) -> usize {
    if body_bytes == 0 {
        0
    } else {
        body_bytes.div_ceil(4)
    }
}

fn fnv1a_salt_seed(salt: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in b"ramjet-tenant-salt\0".iter().chain(salt) {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn chain_fingerprints_seeded(prompt: &[u8], chunk_bytes: usize, seed: u64) -> Vec<u64> {
    if prompt.is_empty() || chunk_bytes == 0 {
        return Vec::new();
    }
    let mut output = Vec::with_capacity(prompt.len().div_ceil(chunk_bytes));
    let mut previous = seed;
    for chunk in prompt.chunks(chunk_bytes) {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in previous.to_le_bytes().iter().chain(chunk) {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        previous = hash;
        output.push(hash);
    }
    output
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::affinity_horizon::AffinityHorizonSource;

    fn config() -> RouterConfig {
        RouterConfig {
            upstreams: vec![
                Url::parse("http://a:8000").unwrap(),
                Url::parse("http://b:8000").unwrap(),
            ],
            alpha: 4.0,
            chunk_bytes: 64,
            max_prefix_bytes: 2 << 20,
            max_overlap_blocks: 32,
            index_capacity: 100_000,
            load_unit_bytes: 32 << 10,
            max_load_units: 8,
            projected_load: false,
            speculation_mode: SpeculationRouteMode::Off,
            speculation_profiles: vec![SpeculationProfile::Standard; 2],
            affinity: Affinity::Prefix,
            affinity_horizon: AffinityHorizonConfig::off(),
            affinity_basis: crate::config::AffinityBasis::Absolute,
            affinity_groups: Vec::new(),
        }
    }

    fn chat(system: &str, user: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }))
        .unwrap()
    }

    #[test]
    fn request_load_estimator_is_shared_bounded_and_conservative() {
        let estimator = RequestLoadEstimator::new(2_048, 32 << 10, 8);
        assert_eq!(estimator.estimate_blocks(1 << 20, 0), 8);
        assert_eq!(estimator.estimate_blocks(1 << 20, 512), 1);
        assert_eq!(estimator.estimate_exact_tokens(1 << 20, 0, 4_096), Some(8));
        assert_eq!(
            estimator.estimate_exact_tokens(1 << 20, 2_048, 4_096),
            Some(8)
        );
        assert_eq!(
            RequestLoadEstimator::new(2_048, 128 << 10, 8).estimate_exact_tokens(
                1 << 20,
                2_048,
                4_096
            ),
            Some(4)
        );
        assert_eq!(
            estimator.estimate_exact_tokens(1 << 20, 4_096, 4_096),
            Some(1)
        );
        assert_eq!(estimator.estimate_exact_tokens(1 << 20, 1, 0), None);
        assert_eq!(estimator.estimate_exact_tokens(1 << 20, 4_097, 4_096), None);
    }

    #[test]
    fn decode_floor_survives_candidate_specific_reservation_recompute() {
        let router = Router::new(config());
        let mut decision = router.route_prepared_with_load_floor(1, &[], 4);
        assert!(
            decision
                .candidate_state
                .iter()
                .all(|candidate| candidate.request_load_units == 4)
        );
        for candidate in &mut decision.candidate_state {
            candidate.request_load_units = 1;
        }
        decision.load_units = 1;
        decision.apply_request_load_floor(4);
        assert!(
            decision
                .candidate_state
                .iter()
                .all(|candidate| candidate.request_load_units == 4)
        );
        assert_eq!(decision.load_units, 4);
    }

    #[test]
    fn model_restriction_fences_dispatch_and_fail_open_but_keeps_full_state() {
        let router = Router::new(config());
        router.set_healthy(0, false);
        router.set_healthy(1, true);
        let mut decision = router.route_prepared(1, &[]);
        assert_eq!(decision.candidates[0], 1);

        assert!(decision.restrict_to(&[true, false]));
        assert_eq!(decision.candidates, [0]);
        assert_eq!(decision.candidate_state.len(), 2);
        assert_eq!(decision.candidate_state[0].index, 0);
        assert!(!decision.candidate_state[0].healthy);
        assert_eq!(decision.candidate_state[1].index, 1);
        assert!(!decision.candidate_state[1].healthy);
        assert_eq!(decision.outcome, Outcome::Single);
    }

    #[test]
    fn model_restriction_rejects_empty_or_wrong_cardinality_masks() {
        let router = Router::new(config());
        for mask in [&[][..], &[false, false][..], &[true][..]] {
            let mut decision = router.route_prepared(1, &[]);
            assert!(!decision.restrict_to(mask));
        }
    }

    #[test]
    fn speculation_profile_moves_only_a_final_score_tie_and_shadow_is_immutable() {
        let mut shadow_config = config();
        shadow_config.speculation_mode = SpeculationRouteMode::Shadow;
        shadow_config.speculation_profiles =
            vec![SpeculationProfile::Mtp, SpeculationProfile::Standard];
        let shadow = Router::new(shadow_config);
        let (decision, observation) =
            shadow.route_prepared_profiled(1, &[], SpeculationPreference::Mtp);
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(observation.outcome, SpeculationRouteOutcome::WouldMove);

        let mut prefer_config = config();
        prefer_config.speculation_mode = SpeculationRouteMode::Prefer;
        prefer_config.speculation_profiles =
            vec![SpeculationProfile::Mtp, SpeculationProfile::Standard];
        let prefer = Router::new(prefer_config);
        let (decision, observation) =
            prefer.route_prepared_profiled(1, &[], SpeculationPreference::Mtp);
        assert_eq!(decision.candidates[0], 0);
        assert_eq!(observation.outcome, SpeculationRouteOutcome::Moved);
    }

    #[test]
    fn speculation_profile_never_overrides_better_prefix_locality() {
        let mut configured = config();
        configured.speculation_mode = SpeculationRouteMode::Prefer;
        configured.speculation_profiles =
            vec![SpeculationProfile::Mtp, SpeculationProfile::Standard];
        let router = Router::new(configured);
        router.observe(1, &[7]);
        let (decision, observation) =
            router.route_prepared_profiled(1, &[7], SpeculationPreference::Mtp);
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(observation.outcome, SpeculationRouteOutcome::ScoreBlocked);
    }

    #[test]
    fn sticky_and_template_shared_requests_co_locate() {
        let router = Router::new(config());
        let first = chat(&"shared ".repeat(100), "one");
        let decision = router.route(&first);
        let home = decision.candidates[0];
        router.observe(home, &router.fingerprints(&first));
        let second = chat(&"shared ".repeat(100), "two");
        let decision = router.route(&second);
        assert_eq!(decision.candidates[0], home);
        assert_eq!(decision.outcome, Outcome::Overlap);
        assert!(decision.overlap_blocks > 0);
    }

    #[test]
    fn weighted_load_reserves_prefill_engine() {
        let mut config = config();
        config.load_unit_bytes = 128;
        config.max_load_units = 4;
        let router = Arc::new(Router::new(config));
        let large = chat(&"cold ".repeat(1_000), "fresh");
        let prefill = router.route(&large);
        assert_eq!(prefill.load_units, 4);
        let _guard = router.acquire(prefill.candidates[0], prefill.load_units);
        let small = router.route(&chat("small", "x"));
        assert_ne!(small.candidates[0], prefill.candidates[0]);
    }

    #[test]
    fn projected_load_preserves_all_cold_placement() {
        let mut baseline_config = config();
        baseline_config.max_load_units = 32;
        let mut projected_config = baseline_config.clone();
        projected_config.projected_load = true;
        let baseline = Router::new(baseline_config);
        let projected = Router::new(projected_config);
        let cold = vec![b'x'; 1 << 20];

        assert_eq!(
            baseline.route(&cold).candidates,
            projected.route(&cold).candidates
        );
    }

    #[test]
    fn projected_load_accounts_for_candidate_specific_uncached_work() {
        let mut baseline_config = config();
        baseline_config.max_load_units = 32;
        let mut projected_config = baseline_config.clone();
        projected_config.projected_load = true;
        let baseline = Arc::new(Router::new(baseline_config));
        let projected = Arc::new(Router::new(projected_config));
        let prompt = vec![b'x'; 1 << 20];

        for router in [&baseline, &projected] {
            router.observe(0, &router.fingerprints(&prompt));
        }
        let _baseline_load = baseline.acquire(0, 9);
        let _projected_load = projected.acquire(0, 9);

        assert_eq!(baseline.route(&prompt).candidates[0], 1);
        assert_eq!(projected.route(&prompt).candidates[0], 0);
    }

    #[test]
    fn projected_load_does_not_change_single_unit_requests() {
        let mut baseline_config = config();
        baseline_config.max_load_units = 32;
        let mut projected_config = baseline_config.clone();
        projected_config.projected_load = true;
        let baseline = Arc::new(Router::new(baseline_config));
        let projected = Arc::new(Router::new(projected_config));
        let prompt = vec![b'x'; 16 << 10];

        for router in [&baseline, &projected] {
            router.observe(0, &router.fingerprints(&prompt));
        }
        let _baseline_load = baseline.acquire(0, 9);
        let _projected_load = projected.acquire(0, 9);

        assert_eq!(
            baseline.route(&prompt).candidates,
            projected.route(&prompt).candidates
        );
    }

    #[test]
    fn projected_sort_retains_each_candidates_admission_reservation() {
        let mut projected_config = config();
        projected_config.max_load_units = 32;
        projected_config.projected_load = true;
        let router = Arc::new(Router::new(projected_config));
        let prompt = vec![b'x'; 1 << 20];
        router.observe(0, &router.fingerprints(&prompt));
        let _warm_load = router.acquire(0, 9);

        let decision = router.route(&prompt);
        let warm = decision
            .candidate_state
            .iter()
            .find(|candidate| candidate.index == 0)
            .unwrap();
        let cold = decision
            .candidate_state
            .iter()
            .find(|candidate| candidate.index == 1)
            .unwrap();
        assert_eq!(warm.request_load_units, 1);
        assert_eq!(cold.request_load_units, 32);
        assert_eq!(decision.load_units, warm.request_load_units);

        let cold_units = cold.request_load_units;
        let _failover_load = router.acquire(1, cold_units);
        assert_eq!(router.state(1).map(|state| state.1), Some(cold_units));
    }

    fn agent_turn(system: &str, history: &[&str]) -> Vec<u8> {
        let mut messages = vec![json!({"role": "system", "content": system})];
        for (turn, content) in history.iter().enumerate() {
            let role = if turn % 2 == 0 { "user" } else { "assistant" };
            messages.push(json!({"role": role, "content": content}));
        }
        serde_json::to_vec(&json!({"model": "m", "messages": messages})).unwrap()
    }

    /// Replica `home` has served a session's history and `peers` only the
    /// shared system prompt, which alone spans more blocks than the cap.
    fn warm_session(router: &Router, home: usize, peers: &[usize]) -> Vec<u8> {
        let system = "shared agent manual ".repeat(200);
        let task = "session specific task and tool output ".repeat(80);
        router.observe(home, &router.fingerprints(&agent_turn(&system, &[&task])));
        for &peer in peers {
            router.observe(
                peer,
                &router.fingerprints(&agent_turn(&system, &["another session"])),
            );
        }
        agent_turn(&system, &[&task, "reply", "next tool result"])
    }

    #[test]
    fn absolute_basis_lets_a_shared_prompt_hide_session_history() {
        let router = Arc::new(Router::new(config()));
        let follow_up = warm_session(&router, 0, &[1]);
        let _load = router.acquire(0, 1);
        let decision = router.route(&follow_up);
        let state = |index| {
            decision
                .candidate_state
                .iter()
                .find(|candidate| candidate.index == index)
                .unwrap()
        };
        assert!(state(0).overlap_blocks > state(1).overlap_blocks);
        assert!(state(1).overlap_blocks > 32);
        assert_eq!(state(0).affinity_blocks, 32);
        assert_eq!(state(1).affinity_blocks, 32);
        assert_eq!(decision.candidates[0], 1, "one load unit moves the session");
    }

    #[test]
    fn marginal_basis_keeps_session_history_past_a_shared_prompt() {
        let mut config = config();
        config.affinity_basis = AffinityBasis::Marginal;
        let router = Arc::new(Router::new(config));
        let follow_up = warm_session(&router, 0, &[1]);
        let _load = router.acquire(0, 1);
        let decision = router.route(&follow_up);
        assert_eq!(decision.candidates[0], 0);
        assert_eq!(decision.outcome, Outcome::Overlap);
        assert_eq!(decision.affinity_blocks, 32);
        let peer = &decision.candidate_state[1];
        assert_eq!(peer.index, 1);
        assert_eq!(
            peer.affinity_blocks, 0,
            "the peer's shared prompt is the floor"
        );
        assert!(peer.overlap_blocks > 32, "raw overlap is still reported");

        // The cap still bounds what affinity can buy against load.
        let _more = (0..8).map(|_| router.acquire(0, 1)).collect::<Vec<_>>();
        assert_eq!(router.route(&follow_up).candidates[0], 1);
    }

    #[test]
    fn marginal_basis_equals_absolute_when_a_peer_is_cold() {
        for (warm, load) in [(0, 0), (0, 3), (0, 9), (1, 2)] {
            let decide = |basis| {
                let mut config = config();
                config.affinity_basis = basis;
                let router = Arc::new(Router::new(config));
                let body = chat(&"warm prompt ".repeat(300), "task");
                router.observe(warm, &router.fingerprints(&body));
                let _load = (0..load)
                    .map(|_| router.acquire(warm, 1))
                    .collect::<Vec<_>>();
                router.route(&body)
            };
            // Block ages are wall-clock and differ between the two routers.
            let scored = |decision: &Decision| {
                decision
                    .candidate_state
                    .iter()
                    .map(|candidate| {
                        (
                            candidate.index,
                            candidate.overlap_blocks,
                            candidate.affinity_blocks,
                            candidate.load_units,
                            candidate.request_load_units,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let absolute = decide(AffinityBasis::Absolute);
            let marginal = decide(AffinityBasis::Marginal);
            assert_eq!(absolute.candidates, marginal.candidates);
            assert_eq!(scored(&absolute), scored(&marginal));
            assert_eq!(absolute.outcome, marginal.outcome);
        }
    }

    fn three_upstreams(groups: Vec<usize>) -> RouterConfig {
        let mut config = config();
        config.upstreams.push(Url::parse("http://c:8000").unwrap());
        config.speculation_profiles = vec![SpeculationProfile::Standard; 3];
        config.affinity_basis = AffinityBasis::Marginal;
        config.affinity_groups = groups;
        config
    }

    #[test]
    fn marginal_baseline_comes_from_the_model_peer_group() {
        // Upstream 0 serves another model and never sees this prefix. As one
        // flat group its zero overlap would make the floor zero and the shared
        // prompt would saturate the cap again.
        for (groups, expected) in [(vec![0, 1, 1], 2), (Vec::new(), 1)] {
            let router = Arc::new(Router::new(three_upstreams(groups)));
            let follow_up = warm_session(&router, 2, &[1]);
            let _load = router.acquire(2, 1);
            let mut decision = router.route(&follow_up);
            assert!(decision.restrict_to(&[false, true, true]));
            assert_eq!(decision.candidates[0], expected);
        }
    }

    #[test]
    fn a_non_serving_peer_does_not_lower_the_marginal_floor() {
        let router = Arc::new(Router::new(three_upstreams(Vec::new())));
        let follow_up = warm_session(&router, 2, &[1]);
        router.set_healthy(0, false);
        let _load = router.acquire(2, 1);
        assert_eq!(router.route(&follow_up).candidates[0], 2);
        router.set_healthy(0, true);
        assert_eq!(router.route(&follow_up).candidates[0], 1);
    }

    fn fleet(size: usize, basis: AffinityBasis) -> RouterConfig {
        let mut config = config();
        config.upstreams = (0..size)
            .map(|index| Url::parse(&format!("http://replica-{index}:8000")).unwrap())
            .collect();
        config.speculation_profiles = vec![SpeculationProfile::Standard; size];
        config.affinity_basis = basis;
        config
    }

    #[test]
    fn one_cold_replica_collapses_the_marginal_floor_but_not_relative() {
        // Replica 2 holds the session, 1 only the shared prompt, 0 is cold and
        // serving: the normal state of any fleet larger than two.
        for (basis, expected) in [(AffinityBasis::Marginal, 1), (AffinityBasis::Relative, 2)] {
            let router = Arc::new(Router::new(fleet(3, basis)));
            let follow_up = warm_session(&router, 2, &[1]);
            let _load = router.acquire(2, 1);
            let decision = router.route(&follow_up);
            assert_eq!(decision.candidates[0], expected, "{}", basis.label());
        }
    }

    #[test]
    fn relative_keeps_a_session_home_in_a_forty_replica_fleet() {
        let router = Arc::new(Router::new(fleet(40, AffinityBasis::Relative)));
        // Ten replicas hold the shared prompt, one the session, the rest are cold.
        let follow_up = warm_session(&router, 17, &(20..30).collect::<Vec<_>>());
        let _home_load = router.acquire(17, 3);
        let decision = router.route(&follow_up);
        assert_eq!(decision.candidates[0], 17);
        assert_eq!(decision.outcome, Outcome::Overlap);
        let affinity = |index| {
            decision
                .candidate_state
                .iter()
                .find(|candidate| candidate.index == index)
                .unwrap()
                .affinity_blocks
        };
        assert_eq!(affinity(17), 32);
        assert!(affinity(25) < 32, "trailing the leader costs affinity");
        assert_eq!(affinity(3), 0, "a cold replica trails by the whole cap");

        // The cap still bounds what the session can buy against load.
        let _more = (0..8).map(|_| router.acquire(17, 1)).collect::<Vec<_>>();
        assert_ne!(router.route(&follow_up).candidates[0], 17);
    }

    #[test]
    fn relative_makes_the_same_decisions_as_marginal_for_two_replicas() {
        type Setup = fn(&Router) -> Vec<u8>;
        let setups: [Setup; 4] = [
            |router| warm_session(router, 0, &[1]),
            |router| warm_session(router, 1, &[0]),
            |router| warm_session(router, 0, &[]),
            |router| {
                let body = chat(&"short prompt ".repeat(20), "task");
                router.observe(1, &router.fingerprints(&body));
                body
            },
        ];
        for setup in setups {
            for (home_load, peer_load) in [(0, 0), (1, 0), (0, 1), (5, 0), (9, 0), (9, 9)] {
                let decide = |basis| {
                    let router = Arc::new(Router::new(fleet(2, basis)));
                    let body = setup(&router);
                    let _home = (0..home_load)
                        .map(|_| router.acquire(0, 1))
                        .collect::<Vec<_>>();
                    let _peer = (0..peer_load)
                        .map(|_| router.acquire(1, 1))
                        .collect::<Vec<_>>();
                    router.route(&body)
                };
                let marginal = decide(AffinityBasis::Marginal);
                let relative = decide(AffinityBasis::Relative);
                assert_eq!(marginal.candidates, relative.candidates);
                assert_eq!(marginal.outcome, relative.outcome);
            }
        }
    }

    #[test]
    fn relative_scores_exactly_like_absolute_below_the_cap() {
        let decide = |basis| {
            let router = Arc::new(Router::new(fleet(4, basis)));
            let body = chat(&"prompt ".repeat(120), "task");
            let partial = chat(&"prompt ".repeat(60), "other");
            router.observe(1, &router.fingerprints(&body));
            router.observe(2, &router.fingerprints(&partial));
            let _load = router.acquire(1, 2);
            router.route(&body)
        };
        let absolute = decide(AffinityBasis::Absolute);
        let relative = decide(AffinityBasis::Relative);
        assert!(
            absolute
                .candidate_state
                .iter()
                .all(|c| c.overlap_blocks < 32)
        );
        let credited = |decision: &Decision| {
            decision
                .candidate_state
                .iter()
                .map(|candidate| (candidate.index, candidate.affinity_blocks))
                .collect::<Vec<_>>()
        };
        assert_eq!(absolute.candidates, relative.candidates);
        assert_eq!(credited(&absolute), credited(&relative));
    }

    #[test]
    fn relative_leader_comes_from_serving_peers_of_the_same_group() {
        let mut config = fleet(3, AffinityBasis::Relative);
        config.affinity_groups = vec![0, 1, 1];
        let router = Arc::new(Router::new(config));
        // Upstream 0 serves another model but somehow holds more of the prefix;
        // it must not set the leader for the model's own replicas.
        let follow_up = warm_session(&router, 0, &[1, 2]);
        router.observe(
            2,
            &router.fingerprints(&agent_turn(
                &"shared agent manual ".repeat(200),
                &["session specific task and tool output ".repeat(80).as_str()],
            )),
        );
        let decision = router.route(&follow_up);
        let state = |index| {
            decision
                .candidate_state
                .iter()
                .find(|candidate| candidate.index == index)
                .unwrap()
                .affinity_blocks
        };
        assert_eq!(state(2), 32, "the group's own leader");
        router.set_healthy(2, false);
        let decision = router.route(&follow_up);
        let peer = decision
            .candidate_state
            .iter()
            .find(|candidate| candidate.index == 1)
            .unwrap();
        assert_eq!(peer.affinity_blocks, 32, "a non-serving leader is ignored");
    }

    #[test]
    fn exact_score_tie_prefers_warm_prefix() {
        let mut config = config();
        config.alpha = 1.0;
        config.max_overlap_blocks = 4;
        let router = Arc::new(Router::new(config));
        let body = chat(&"warm ".repeat(100), "task");
        let home = router.route(&body).candidates[0];
        router.observe(home, &router.fingerprints(&body));
        let mut guards = Vec::new();
        for _ in 0..4 {
            guards.push(router.acquire(home, 1));
        }
        let decision = router.route(&body);
        assert_eq!(decision.affinity_blocks, 4);
        assert_eq!(decision.candidates[0], home);
    }

    #[test]
    fn anthropic_and_openai_systems_canonicalize_equally() {
        let router = Router::new(config());
        let openai = br#"{"messages":[{"role":"system","content":"shared system"},{"role":"user","content":"hello"}],"tools":[{"name":"lookup"}]}"#;
        let anthropic = br#"{"system":"shared system","tools":[{"name":"lookup"}],"messages":[{"role":"user","content":"hello"}]}"#;
        assert_eq!(router.fingerprints(openai), router.fingerprints(anthropic));
    }

    #[test]
    fn unhealthy_upstream_sorts_last() {
        let router = Router::new(config());
        let body = chat("sys", "hello");
        let winner = router.route(&body).candidates[0];
        router.observe(winner, &router.fingerprints(&body));
        router.set_healthy(winner, false);
        let decision = router.route(&body);
        assert_eq!(decision.candidates.last(), Some(&winner));
    }

    #[test]
    fn drained_upstream_sorts_last_and_is_not_a_serving_candidate() {
        let router = Router::new(config());
        let body = chat("sys", "hello");
        let winner = router.route(&body).candidates[0];
        router.observe(winner, &router.fingerprints(&body));
        // Warm prefix affinity would normally pin this request to `winner`.
        router.set_drained(winner, true);
        let decision = router.route(&body);
        assert_eq!(decision.candidates.last(), Some(&winner));
        let drained = decision
            .candidate_state
            .iter()
            .find(|state| state.index == winner)
            .expect("candidate present");
        assert!(
            !drained.healthy,
            "a drained replica must not be offered as a serving candidate"
        );
    }

    #[test]
    fn drain_is_independent_of_health_and_reversible() {
        let router = Router::new(config());
        let upstream = router.route(&chat("sys", "hello")).candidates[0];
        router.set_drained(upstream, true);
        assert!(router.drained(upstream));
        // Draining must not rewrite health: the replica is still reachable, and
        // `upstream_up` has to keep saying so.
        assert_eq!(router.state(upstream).map(|state| state.3), Some(true));
        router.set_drained(upstream, false);
        assert!(!router.drained(upstream));
    }

    #[test]
    fn drain_mask_is_all_or_nothing() {
        let router = Router::new(config());
        assert!(router.set_drained_mask(&[true, false]));
        assert!(router.drained(0));
        assert!(!router.drained(1));
        assert!(!router.set_drained_mask(&[false]));
        assert!(
            router.drained(0),
            "invalid cardinality must not mutate state"
        );
        assert!(!router.drained(1));
    }

    #[test]
    fn dispatch_reservation_refuses_a_drained_replica() {
        let router = Arc::new(Router::new(config()));
        let upstream = router.route(&chat("sys", "hello")).candidates[0];
        router.set_drained(upstream, true);
        assert!(router.acquire_if_healthy(upstream, 4).is_none());
        assert_eq!(router.inflight(upstream), 0);
        // Resuming restores admission without any health transition.
        router.set_drained(upstream, false);
        let guard = router.acquire_if_healthy(upstream, 4).expect("resumed");
        assert_eq!(router.inflight(upstream), 1);
        drop(guard);
        assert_eq!(router.inflight(upstream), 0);
    }

    #[test]
    fn draining_an_unhealthy_replica_keeps_it_out_after_it_recovers() {
        let router = Arc::new(Router::new(config()));
        let upstream = router.route(&chat("sys", "hello")).candidates[0];
        router.set_healthy(upstream, false);
        router.set_drained(upstream, true);
        // Health recovering alone must not readmit a replica the policy parked.
        router.set_healthy(upstream, true);
        assert!(router.acquire_if_healthy(upstream, 1).is_none());
        router.set_drained(upstream, false);
        assert!(router.acquire_if_healthy(upstream, 1).is_some());
    }

    #[test]
    fn dispatch_reservation_rechecks_current_health_atomically() {
        let router = Arc::new(Router::new(config()));
        let upstream = router.route(&chat("sys", "hello")).candidates[0];
        router.set_healthy(upstream, false);
        assert!(router.acquire_if_healthy(upstream, 4).is_none());
        assert_eq!(
            router.state(upstream).map(|state| (state.0, state.1)),
            Some((0, 0))
        );
        router.set_healthy(upstream, true);
        let guard = router.acquire_if_healthy(upstream, 4).expect("healthy");
        assert_eq!(
            router.state(upstream).map(|state| (state.0, state.1)),
            Some((1, 4))
        );
        drop(guard);
    }

    #[test]
    fn fail_open_reservation_ignores_health_but_never_a_drain() {
        let router = Arc::new(Router::new(config()));
        let upstream = router.route(&chat("sys", "hello")).candidates[0];
        router.set_healthy(upstream, false);
        // A starved probe marked this replica down; the fail-open path still has
        // to be able to reserve on it, because shedding the request is worse.
        let guard = router
            .acquire_failing_open(upstream, 2)
            .expect("unhealthy replica is still reservable when failing open");
        assert_eq!(router.inflight(upstream), 1);
        drop(guard);
        // Parking is a deliberate decision by an actor that may stop the
        // container, so it outranks fail-open.
        router.set_drained(upstream, true);
        assert!(router.acquire_failing_open(upstream, 2).is_none());
        assert_eq!(router.inflight(upstream), 0);
    }

    #[test]
    fn reservation_can_shrink_without_releasing_inflight() {
        let router = Arc::new(Router::new(config()));
        let mut guard = router.acquire(0, 4);
        assert_eq!(
            router.state(0).map(|state| (state.0, state.1)),
            Some((1, 4))
        );
        assert!(guard.reduce_to(1));
        assert_eq!(
            router.state(0).map(|state| (state.0, state.1)),
            Some((1, 1))
        );
        assert!(!guard.reduce_to(2));
        assert_eq!(
            router.state(0).map(|state| (state.0, state.1)),
            Some((1, 1))
        );
        drop(guard);
        assert_eq!(
            router.state(0).map(|state| (state.0, state.1)),
            Some((0, 0))
        );
    }

    #[test]
    fn recovered_upstream_reenters_routing() {
        let router = Router::new(config());
        let body = chat(&"recovery ".repeat(100), "hello");
        let home = router.route(&body).candidates[0];
        router.observe(home, &router.fingerprints(&body));
        router.set_healthy(home, false);
        assert_ne!(router.route(&body).candidates[0], home);
        router.set_healthy(home, true);
        assert_eq!(router.route(&body).candidates[0], home);
    }

    #[test]
    fn forget_drops_only_blocks_nothing_served_since() {
        let router = Router::new(config());
        let start = Instant::now();
        let shared = [1_u64, 2];
        let evicted = [1_u64, 2, 30, 31];
        router.observe_at(0, &evicted, None, start);
        // Another conversation refreshes the shared system prompt later.
        router.observe_at(0, &[1, 2, 40], None, start + Duration::from_secs(5));
        router.forget(0, &evicted, Some(start));
        let decision = router.route_prepared_at(1, &evicted, start + Duration::from_secs(6));
        let home = decision
            .candidate_state
            .iter()
            .find(|candidate| candidate.index == 0)
            .unwrap();
        assert_eq!(home.overlap_blocks, shared.len());
    }

    #[test]
    fn fingerprints_match_legacy_goldens() {
        let router = Router::new(config());
        let cases: &[(&[u8], &[u64])] = &[
            (
                br#"{"messages":[{"role":"system","content":"shared system"},{"role":"user","content":"hello"}],"tools":[{"name":"lookup","description":"x"}]}"#,
                &[1_194_147_559_601_608_630, 12_960_585_294_022_105_508],
            ),
            (
                br#"{"system":"shared system","tools":[{"description":"x","name":"lookup"}],"messages":[{"content":"hello","role":"user"}]}"#,
                &[1_194_147_559_601_608_630, 12_960_585_294_022_105_508],
            ),
            (
                br#"{"messages":[{"role":"assistant","content":"","reasoning":"think","tool_calls":[{"id":"call-1","function":{"name":"lookup","arguments":"{}"}}]}],"reasoning_effort":"high"}"#,
                &[
                    1_364_963_793_087_020_995,
                    7_759_282_652_774_235_360,
                    15_258_068_751_277_170_983,
                ],
            ),
            (
                br#"{"system":"x","messages":"not-an-array"}"#,
                &[7_245_889_978_181_980_159],
            ),
        ];
        for (body, expected) in cases {
            assert_eq!(router.fingerprints(body), *expected);
        }
    }

    #[test]
    fn fingerprints_ignore_nested_object_insertion_order() {
        let router = Router::new(config());
        let first = br#"{"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"z":{"type":"integer"},"a":{"type":"string"}}}}}]}"#;
        let second = br#"{"tools":[{"function":{"parameters":{"properties":{"a":{"type":"string"},"z":{"type":"integer"}},"type":"object"},"name":"lookup"},"type":"function"}],"messages":[{"content":"hello","role":"user"}]}"#;
        assert_eq!(router.fingerprints(first), router.fingerprints(second));
    }

    #[test]
    fn fingerprints_include_prompt_rendering_controls() {
        let cases = [
            (
                "chat_template_kwargs",
                json!({"enable_thinking": true}),
                json!({"enable_thinking": false}),
            ),
            ("enable_thinking", json!(true), json!(false)),
            ("preserve_thinking", json!(true), json!(false)),
            (
                "mm_processor_kwargs",
                json!({"max_pixels": 1_048_576}),
                json!({"max_pixels": 2_097_152}),
            ),
            ("add_generation_prompt", json!(true), json!(false)),
            ("continue_final_message", json!(true), json!(false)),
        ];

        for (key, first_value, second_value) in cases {
            let router = Router::new(config());
            let mut first = json!({
                "messages": [{"role": "user", "content": "hello"}],
            });
            first
                .as_object_mut()
                .expect("request is an object")
                .insert(key.to_owned(), first_value);
            let mut second = json!({
                "messages": [{"role": "user", "content": "hello"}],
            });
            second
                .as_object_mut()
                .expect("request is an object")
                .insert(key.to_owned(), second_value);

            let first_body = serde_json::to_vec(&first).unwrap();
            let second_body = serde_json::to_vec(&second).unwrap();
            let first_fingerprints = router.fingerprints(&first_body);
            let second_fingerprints = router.fingerprints(&second_body);
            assert_ne!(
                first_fingerprints, second_fingerprints,
                "{key} must affect the canonical prompt"
            );

            router.observe(0, &first_fingerprints);
            let decision = router.route_prepared(second_body.len(), &second_fingerprints);
            assert!(
                decision.overlap_blocks < decision.total_blocks,
                "a changed {key} must not claim the complete cached prefix"
            );
        }
    }

    #[test]
    fn prompt_rendering_control_object_order_is_canonical() {
        let router = Router::new(config());
        let first = br#"{"messages":[{"role":"user","content":"hello"}],"chat_template_kwargs":{"enable_thinking":true,"nested":{"z":1,"a":2}},"mm_processor_kwargs":{"max_pixels":1048576,"min_pixels":3136},"enable_thinking":true,"preserve_thinking":false,"add_generation_prompt":true,"continue_final_message":false}"#;
        let second = br#"{"continue_final_message":false,"add_generation_prompt":true,"preserve_thinking":false,"enable_thinking":true,"mm_processor_kwargs":{"min_pixels":3136,"max_pixels":1048576},"chat_template_kwargs":{"nested":{"a":2,"z":1},"enable_thinking":true},"messages":[{"content":"hello","role":"user"}]}"#;
        assert_eq!(router.fingerprints(first), router.fingerprints(second));
    }

    #[test]
    fn prepared_route_reuses_returned_fingerprints() {
        let router = Router::new(config());
        let body = chat(&"long shared prompt ".repeat(100), "task");
        let expected = router.fingerprints(&body);
        let (decision, fingerprints) = router.route_with_fingerprints(&body);
        assert_eq!(fingerprints, expected);
        assert_eq!(decision.total_blocks, expected.len());
        router.observe(decision.candidates[0], &fingerprints);
        assert!(router.route(&body).overlap_blocks > 0);
    }

    fn horizon_router(mode: AffinityHorizonMode, source: AffinityHorizonSource) -> Router {
        let mut configured = config();
        configured.affinity_horizon = AffinityHorizonConfig {
            mode,
            source: Some(source),
            ..AffinityHorizonConfig::off()
        };
        Router::new(configured)
    }

    fn candidate(decision: &Decision, index: usize) -> &CandidateState {
        decision
            .candidate_state
            .iter()
            .find(|state| state.index == index)
            .unwrap()
    }

    #[test]
    fn off_mode_records_block_ages_but_never_scores_them() {
        let router = Router::new(config());
        let chain = (1..=40).collect::<Vec<u64>>();
        let start = Instant::now();
        router.observe_at(1, &chain, Some(10_000), start);
        let (decision, observation) =
            router.route_prepared_observed_at(1, &chain, start + Duration::from_hours(24));
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(decision.outcome, Outcome::Overlap);
        assert_eq!(observation, AffinityHorizonObservation::off());
        let warm = candidate(&decision, 1);
        assert_eq!(warm.overlap_blocks, 40);
        assert_eq!(warm.stale_blocks, 0);
        assert_eq!(warm.horizon_ms, None);
        assert_eq!(warm.overlap_ages_ms, vec![[40, 86_400_000]]);
        assert!(candidate(&decision, 0).overlap_ages_ms.is_empty());
    }

    #[test]
    fn enforce_drops_a_stale_prefix_and_reports_the_move() {
        let router = Arc::new(horizon_router(
            AffinityHorizonMode::Enforce,
            AffinityHorizonSource::Static { seconds: 60 },
        ));
        let chain = (1..=40).collect::<Vec<u64>>();
        let start = Instant::now();
        router.observe_at(1, &chain, None, start);
        // Raw scoring would keep the warm replica despite one unit of load.
        let _guard = router.acquire(1, 1);

        let (decision, observation) =
            router.route_prepared_observed_at(1, &chain, start + Duration::from_secs(30));
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(observation.outcome, "fresh");
        assert_eq!(observation.mode, "enforce");
        assert_eq!(observation.source, "static");
        assert_eq!(candidate(&decision, 1).horizon_ms, Some(60_000));

        let (decision, observation) =
            router.route_prepared_observed_at(1, &chain, start + Duration::from_mins(2));
        assert_eq!(decision.candidates[0], 0, "stale prefix must not win");
        assert_eq!(observation.outcome, "moved");
        assert_eq!(decision.outcome, Outcome::Load);
        let stale = candidate(&decision, 1);
        assert_eq!(stale.overlap_blocks, 0);
        assert_eq!(stale.affinity_blocks, 0);
        assert_eq!(stale.stale_blocks, 40);
        assert_eq!(stale.overlap_ages_ms, vec![[40, 120_000]]);
        // A cold request reserves its full prefill on the stale replica too.
        assert_eq!(
            stale.request_load_units,
            candidate(&decision, 0).request_load_units
        );
    }

    #[test]
    fn observe_mode_keeps_raw_placement_and_reports_what_would_change() {
        let router = Arc::new(horizon_router(
            AffinityHorizonMode::Observe,
            AffinityHorizonSource::Static { seconds: 60 },
        ));
        let chain = (1..=40).collect::<Vec<u64>>();
        let start = Instant::now();
        router.observe_at(1, &chain, None, start);
        let _guard = router.acquire(1, 1);
        let (decision, observation) =
            router.route_prepared_observed_at(1, &chain, start + Duration::from_mins(2));
        assert_eq!(decision.candidates[0], 1, "observe must not move traffic");
        assert_eq!(observation.outcome, "would_move");
        let warm = candidate(&decision, 1);
        assert_eq!(warm.overlap_blocks, 40);
        assert_eq!(warm.affinity_blocks, 32);
        assert_eq!(warm.stale_blocks, 40);
        assert_eq!(warm.horizon_ms, Some(60_000));
    }

    #[test]
    fn a_served_response_refreshes_only_the_blocks_it_touched() {
        let router = horizon_router(
            AffinityHorizonMode::Enforce,
            AffinityHorizonSource::Static { seconds: 60 },
        );
        let start = Instant::now();
        router.observe_at(1, &[1, 2, 3, 4], None, start);
        router.observe_at(1, &[1, 2], None, start + Duration::from_secs(100));
        let (decision, observation) =
            router.route_prepared_observed_at(1, &[1, 2, 3, 4], start + Duration::from_secs(130));
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(observation.outcome, "trimmed");
        let warm = candidate(&decision, 1);
        assert_eq!(warm.overlap_blocks, 2);
        assert_eq!(warm.stale_blocks, 2);
        assert_eq!(warm.overlap_ages_ms, vec![[2, 30_000], [2, 130_000]]);
    }

    #[test]
    fn invalidating_a_replica_cache_forgets_its_prefixes_and_fill() {
        let router = horizon_router(
            AffinityHorizonMode::Enforce,
            AffinityHorizonSource::Fill {
                capacity_tokens: vec![Some(1_000), Some(1_000)],
            },
        );
        let chain = (1..=8).collect::<Vec<u64>>();
        let start = Instant::now();
        let at = |seconds: u64| start + Duration::from_secs(seconds);
        router.observe_at(0, &chain, Some(1_200), start);
        router.observe_at(1, &chain, Some(1_200), start);
        let (decision, _) = router.route_prepared_observed_at(1, &chain, at(10));
        assert_eq!(candidate(&decision, 1).overlap_blocks, 8);
        assert_eq!(candidate(&decision, 1).horizon_ms, Some(10_000));

        // The engine slept and discarded its KV cache.
        router.invalidate_cache(1);
        let (decision, _) = router.route_prepared_observed_at(1, &chain, at(20));
        assert_eq!(candidate(&decision, 1).overlap_blocks, 0);
        assert_eq!(candidate(&decision, 1).stale_blocks, 0);
        assert_eq!(
            candidate(&decision, 1).horizon_ms,
            None,
            "fill restarts empty"
        );
        assert_eq!(decision.candidates[0], 0, "the warm replica now wins");
        assert_eq!(candidate(&decision, 0).overlap_blocks, 8);
    }

    #[test]
    fn fill_horizon_calibrates_from_tokens_the_router_served() {
        let router = horizon_router(
            AffinityHorizonMode::Enforce,
            AffinityHorizonSource::Fill {
                capacity_tokens: vec![Some(1_000), Some(1_000)],
            },
        );
        let chain = (1..=8).collect::<Vec<u64>>();
        let start = Instant::now();
        let at = |seconds: u64| start + Duration::from_secs(seconds);
        router.observe_at(1, &chain, Some(600), start);

        // Under one capacity of fill nothing has been evicted, however old.
        let (decision, observation) = router.route_prepared_observed_at(1, &chain, at(3_600));
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(observation.outcome, "fresh");
        assert_eq!(candidate(&decision, 1).horizon_ms, None);

        // 1,200 tokens now cover the capacity: the horizon is the age of the
        // oldest fill still needed, which is the chain's own age.
        router.observe_at(1, &[100, 101], Some(600), at(10));
        let (decision, _) = router.route_prepared_observed_at(1, &chain, at(20));
        assert_eq!(candidate(&decision, 1).horizon_ms, Some(20_000));
        assert_eq!(candidate(&decision, 1).overlap_blocks, 8);
        assert_eq!(router.affinity_horizons()[0], None);

        // Another 600 tokens push the chain's fill out of the capacity window.
        router.observe_at(1, &[200, 201], Some(600), at(30));
        let (decision, observation) = router.route_prepared_observed_at(1, &chain, at(40));
        let stale = candidate(&decision, 1);
        assert_eq!(stale.horizon_ms, Some(30_000));
        assert_eq!(stale.overlap_blocks, 0);
        assert_eq!(stale.stale_blocks, 8);
        assert_ne!(observation.outcome, "fresh");

        // Serving the chain again makes it the newest fill.
        router.observe_at(1, &chain, Some(100), at(40));
        let (decision, observation) = router.route_prepared_observed_at(1, &chain, at(41));
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(candidate(&decision, 1).overlap_blocks, 8);
        assert_eq!(observation.outcome, "fresh");
    }

    #[test]
    fn horizon_without_any_served_prefix_reports_no_overlap() {
        let router = horizon_router(
            AffinityHorizonMode::Enforce,
            AffinityHorizonSource::Static { seconds: 1 },
        );
        let (decision, observation) = router.route_prepared_observed_at(1, &[9], Instant::now());
        assert_eq!(observation.outcome, "no_overlap");
        assert_eq!(decision.outcome, Outcome::RoundRobin);
    }

    #[test]
    fn concurrent_completions_stamp_the_index_in_lock_order() {
        let mut configured = config();
        configured.affinity_horizon = AffinityHorizonConfig {
            mode: AffinityHorizonMode::Observe,
            source: Some(AffinityHorizonSource::Fill {
                capacity_tokens: vec![Some(u64::MAX), Some(u64::MAX)],
            }),
            ..AffinityHorizonConfig::off()
        };
        let router = Arc::new(Router::new(configured));
        let threads = (0..8)
            .map(|_| {
                let router = Arc::clone(&router);
                std::thread::spawn(move || {
                    for _ in 0..2_000 {
                        router.observe_served(0, &[42], Some(1));
                    }
                })
            })
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().unwrap();
        }
        let inner = router.inner.lock();
        let state = &inner.states[0];
        let samples = state.horizon.fill_samples();
        assert!(
            samples
                .iter()
                .zip(samples.iter().skip(1))
                .all(|(older, newer)| older.0 < newer.0),
            "fill samples are recorded in time order"
        );
        assert_eq!(samples.iter().map(|sample| sample.1).sum::<u64>(), 16_000);
        // The last writer under the lock holds the newest instant, so the
        // index can never be left older than the fill model.
        assert_eq!(
            state.lru.peek(&42).copied(),
            samples.last().map(|sample| sample.0)
        );
    }

    /// Leader 0 holds a 40-block system prompt plus 32 session blocks, peer 1
    /// only the system prompt, peer 2 nothing.
    fn spillover_fleet(basis: AffinityBasis) -> (Arc<Router>, Vec<u64>) {
        let router = Arc::new(Router::new(fleet(3, basis)));
        let chain = (1..=72).collect::<Vec<u64>>();
        router.observe(0, &chain);
        router.observe(1, &chain[..40]);
        (router, chain)
    }

    #[test]
    fn relative_spillover_prefers_a_warm_peer_over_a_cold_one() {
        let (router, chain) = spillover_fleet(AffinityBasis::Relative);
        let _leader = (0..9).map(|_| router.acquire(0, 1)).collect::<Vec<_>>();
        let _warm = router.acquire(1, 1);
        let decision = router.route_prepared(1, &chain);
        assert_eq!(candidate(&decision, 0).affinity_blocks, 32);
        let warm = candidate(&decision, 1).affinity_blocks;
        assert!(
            warm > 4,
            "the warm peer saves the whole system prompt over a cold one: {warm}"
        );
        assert!(warm < 32, "but still trails the leader");
        assert_eq!(candidate(&decision, 2).affinity_blocks, 0);
        assert_eq!(
            decision.candidates[0], 1,
            "spillover keeps the system prompt warm"
        );
        // Leader to coldest is still exactly one cap.
        assert_eq!(
            candidate(&decision, 0).affinity_blocks - candidate(&decision, 2).affinity_blocks,
            32
        );
    }

    #[test]
    fn relative_credit_is_monotone_in_overlap_across_a_wide_spread() {
        let cap = 32;
        for lead in [0_usize, 1, 31, 32, 33, 64, 72, 500] {
            for floor in 0..=lead.min(80) {
                let peers = PeerOverlap { floor, lead };
                let leader_credit = lead.min(cap);
                let mut previous = None;
                for overlap in floor..=lead {
                    let credit = credited_affinity(AffinityBasis::Relative, overlap, peers, cap);
                    assert!(credit <= cap);
                    if let Some(previous) = previous {
                        assert!(credit >= previous, "{floor}..{lead} at {overlap}");
                    }
                    if overlap > floor && lead > 0 {
                        assert!(credit > 0, "warmer than the floor at {overlap}");
                    }
                    if overlap < lead && lead > 0 {
                        assert!(
                            credit < leader_credit,
                            "trailing peer must never tie leader: {floor}..{lead} at {overlap} got {credit}"
                        );
                    }
                    previous = Some(credit);
                }
                assert_eq!(
                    credited_affinity(AffinityBasis::Relative, lead, peers, cap),
                    leader_credit
                );
                if lead - floor <= cap {
                    // Inside one cap every pairwise difference is exact.
                    for overlap in floor..=lead {
                        assert_eq!(
                            credited_affinity(AffinityBasis::Relative, overlap, peers, cap),
                            leader_credit - (lead - overlap)
                        );
                    }
                } else {
                    assert_eq!(
                        credited_affinity(AffinityBasis::Relative, floor, peers, cap),
                        0
                    );
                }
            }
        }
    }

    #[test]
    fn relative_preserves_leader_advantage_with_cold_replicas() {
        let cap = 32;
        // [320, 311, 0]: trailing warm peer (311) must never round up to tie
        // the leader (320) at cap=32, and preserves exact 9-block separation.
        let peers = PeerOverlap {
            floor: 0,
            lead: 320,
        };
        let leader = credited_affinity(AffinityBasis::Relative, 320, peers, cap);
        let warm = credited_affinity(AffinityBasis::Relative, 311, peers, cap);
        let cold = credited_affinity(AffinityBasis::Relative, 0, peers, cap);
        assert_eq!(leader, 32);
        assert_eq!(warm, 23);
        assert_eq!(cold, 0);
        assert!(warm < leader);
        assert!(warm > cold);

        // [170, 160] vs [170, 160, 0]: introducing a cold replica must not
        // collapse the 10-block separation between leader and warm peer.
        let no_cold = PeerOverlap {
            floor: 160,
            lead: 170,
        };
        let with_cold = PeerOverlap {
            floor: 0,
            lead: 170,
        };
        let sep_without_cold = credited_affinity(AffinityBasis::Relative, 170, no_cold, cap)
            - credited_affinity(AffinityBasis::Relative, 160, no_cold, cap);
        let sep_with_cold = credited_affinity(AffinityBasis::Relative, 170, with_cold, cap)
            - credited_affinity(AffinityBasis::Relative, 160, with_cold, cap);
        assert_eq!(sep_without_cold, 10);
        assert_eq!(sep_with_cold, 10);
        assert!(credited_affinity(AffinityBasis::Relative, 160, with_cold, cap) > 0);
        assert_eq!(
            credited_affinity(AffinityBasis::Relative, 0, with_cold, cap),
            0
        );

        // Edge case: small caps still keep leader > trailing and warm > floor when cap >= 2.
        for small_cap in [1_usize, 2, 3] {
            let wide = PeerOverlap {
                floor: 0,
                lead: 100,
            };
            let lead_c = credited_affinity(AffinityBasis::Relative, 100, wide, small_cap);
            let trail_c = credited_affinity(AffinityBasis::Relative, 99, wide, small_cap);
            let floor_c = credited_affinity(AffinityBasis::Relative, 0, wide, small_cap);
            assert_eq!(lead_c, small_cap);
            assert!(trail_c < lead_c, "cap={small_cap}");
            assert_eq!(floor_c, 0);
            if small_cap >= 2 {
                assert!(
                    credited_affinity(AffinityBasis::Relative, 1, wide, small_cap) >= 1,
                    "cap={small_cap}"
                );
            }
        }
    }

    #[test]
    fn fail_open_scoring_keeps_peer_relative_affinity() {
        for basis in [AffinityBasis::Marginal, AffinityBasis::Relative] {
            let (router, chain) = spillover_fleet(basis);
            for upstream in 0..3 {
                router.set_healthy(upstream, false);
            }
            let decision = router.route_prepared(1, &chain);
            assert_eq!(
                candidate(&decision, 0).affinity_blocks,
                32,
                "{}: fail-open still measures against the fleet",
                basis.label()
            );
            assert_eq!(candidate(&decision, 2).affinity_blocks, 0);
            assert_eq!(decision.candidates[0], 0, "{}", basis.label());
            assert_eq!(decision.outcome, Outcome::Overlap);
        }
        // A drained replica is never a fail-open target, so it is no peer.
        let (router, chain) = spillover_fleet(AffinityBasis::Marginal);
        router.set_drained(2, true);
        router.set_healthy(0, false);
        router.set_healthy(1, false);
        let decision = router.route_prepared(1, &chain);
        assert_eq!(
            candidate(&decision, 0).affinity_blocks,
            32,
            "floor comes from the 40-block peer, not the drained cold one"
        );
    }

    fn route_eligible_at(
        router: &Router,
        fingerprints: &[u64],
        preference: SpeculationPreference,
        eligible: &[bool],
    ) -> (
        Decision,
        SpeculationRouteObservation,
        AffinityHorizonObservation,
    ) {
        router.route_prepared_profiled_with_load_floor(1, fingerprints, 1, preference, eligible)
    }

    #[test]
    fn an_ineligible_replica_does_not_decide_outcome_or_order() {
        let router = Router::new(fleet(3, AffinityBasis::Absolute));
        let chain = (1..=20).collect::<Vec<u64>>();
        router.observe(0, &chain);
        let (mut decision, _, _) = route_eligible_at(
            &router,
            &chain,
            SpeculationPreference::Neutral,
            &[false, true, true],
        );
        assert_ne!(decision.candidates[0], 0);
        assert_eq!(decision.overlap_blocks, 0);
        assert_eq!(
            decision.outcome,
            Outcome::RoundRobin,
            "no eligible replica has overlap"
        );
        let last = decision.candidate_state.last().unwrap();
        assert_eq!(last.index, 0);
        assert!(!last.healthy);
        assert_eq!(decision.candidate_state.len(), 3);
        assert!(decision.restrict_to(&[false, true, true]));
        assert_eq!(decision.candidates.len(), 2);
        assert_eq!(decision.outcome, Outcome::RoundRobin);

        // Without a mask the same request is an overlap decision on 0.
        let decision = router.route_prepared(1, &chain);
        assert_eq!(decision.candidates[0], 0);
        assert_eq!(decision.outcome, Outcome::Overlap);
    }

    #[test]
    fn an_ineligible_replica_does_not_set_the_speculation_baseline() {
        let mut configured = fleet(3, AffinityBasis::Absolute);
        configured.speculation_mode = SpeculationRouteMode::Shadow;
        configured.speculation_profiles = vec![
            SpeculationProfile::Mtp,
            SpeculationProfile::Standard,
            SpeculationProfile::Standard,
        ];
        let router = Router::new(configured);
        let chain = (1..=20).collect::<Vec<u64>>();
        router.observe(0, &chain);
        let (_, observation, _) =
            route_eligible_at(&router, &chain, SpeculationPreference::Mtp, &[true; 3]);
        assert_eq!(observation.outcome, SpeculationRouteOutcome::Match);
        let (_, observation, _) = route_eligible_at(
            &router,
            &chain,
            SpeculationPreference::Mtp,
            &[false, true, true],
        );
        assert_eq!(
            observation.outcome,
            SpeculationRouteOutcome::Unavailable,
            "the only MTP replica cannot serve this model"
        );
    }

    #[test]
    fn prefer_mode_breaks_ties_among_eligible_replicas_only() {
        let mut configured = fleet(3, AffinityBasis::Absolute);
        configured.speculation_mode = SpeculationRouteMode::Prefer;
        configured.speculation_profiles = vec![
            SpeculationProfile::Mtp,
            SpeculationProfile::Standard,
            SpeculationProfile::Mtp,
        ];
        let router = Router::new(configured);
        let chain = (1..=20).collect::<Vec<u64>>();
        // Replica 0 is warm but ineligible; 1 and 2 tie.
        router.observe(0, &chain);
        for _ in 0..6 {
            let (decision, observation, _) = route_eligible_at(
                &router,
                &chain,
                SpeculationPreference::Mtp,
                &[false, true, true],
            );
            assert_eq!(decision.candidates[0], 2, "the eligible MTP replica wins");
            assert!(matches!(
                observation.outcome,
                SpeculationRouteOutcome::Match | SpeculationRouteOutcome::Moved
            ));
        }
    }

    fn observed_fleet(basis: AffinityBasis, size: usize) -> Router {
        let mut configured = fleet(size, basis);
        configured.affinity_horizon = AffinityHorizonConfig {
            mode: AffinityHorizonMode::Observe,
            source: Some(AffinityHorizonSource::Static { seconds: 60 }),
            ..AffinityHorizonConfig::off()
        };
        Router::new(configured)
    }

    #[test]
    fn horizon_observation_ignores_ineligible_replicas() {
        let router = observed_fleet(AffinityBasis::Absolute, 3);
        let chain = (1..=20).collect::<Vec<u64>>();
        let now = Instant::now();
        // Only the ineligible replica has served this prefix, long ago.
        router.observe_at(
            0,
            &chain,
            None,
            now.checked_sub(Duration::from_mins(10)).unwrap(),
        );
        let (_, _, horizon) = router.route_eligible(
            1,
            &chain,
            1,
            SpeculationPreference::Neutral,
            &[false, true, true],
            now,
        );
        assert_eq!(horizon.outcome, "no_overlap");
        let (_, _, horizon) = router.route_eligible(
            1,
            &chain,
            1,
            SpeculationPreference::Neutral,
            &[true; 3],
            now,
        );
        assert_eq!(horizon.outcome, "would_move");
    }

    #[test]
    fn horizon_trim_is_detected_on_credited_affinity_above_the_cap() {
        // Both raw and fresh overlap exceed the cap on every replica, so the
        // capped raw overlap never changes, but the marginal credit does.
        let router = observed_fleet(AffinityBasis::Marginal, 2);
        let chain = (1..=60).collect::<Vec<u64>>();
        let now = Instant::now();
        router.observe_at(
            0,
            &chain,
            None,
            now.checked_sub(Duration::from_mins(10)).unwrap(),
        );
        router.observe_at(0, &chain[..50], None, now);
        router.observe_at(1, &chain[..40], None, now);
        let (decision, horizon) = router.route_prepared_observed_at(1, &chain, now);
        assert_eq!(decision.candidates[0], 0);
        assert_eq!(candidate(&decision, 0).stale_blocks, 10);
        assert_eq!(candidate(&decision, 0).affinity_blocks, 20, "raw credit");
        assert_eq!(horizon.outcome, "trimmed");

        // Absolute scoring of the same shape is unaffected by the stale tail.
        let router = observed_fleet(AffinityBasis::Absolute, 2);
        router.observe_at(
            0,
            &chain,
            None,
            now.checked_sub(Duration::from_mins(10)).unwrap(),
        );
        router.observe_at(0, &chain[..50], None, now);
        router.observe_at(1, &chain[..40], None, now);
        let (_, horizon) = router.route_prepared_observed_at(1, &chain, now);
        assert_eq!(horizon.outcome, "fresh");
    }

    #[test]
    fn promote_keeps_the_remaining_fallback_order() {
        let router = Arc::new(Router::new(fleet(5, AffinityBasis::Absolute)));
        let _loads = (0..5)
            .flat_map(|upstream| (0..upstream).map(move |_| upstream))
            .map(|upstream| router.acquire(upstream, 1))
            .collect::<Vec<_>>();
        let mut decision = router.route_prepared(1, &[]);
        assert_eq!(decision.candidates, [0, 1, 2, 3, 4]);
        assert!(decision.promote(3));
        assert_eq!(
            decision.candidates,
            [3, 0, 1, 2, 4],
            "the router's best replica stays first in line behind the promotion"
        );
        assert_eq!(
            decision
                .candidate_state
                .iter()
                .map(|state| (state.index, state.rank))
                .collect::<Vec<_>>(),
            [(3, 0), (0, 1), (1, 2), (2, 3), (4, 4)]
        );
        assert_eq!(
            decision.load_units,
            candidate(&decision, 3).request_load_units
        );
        assert!(decision.prefer_upstream(4));
        assert_eq!(decision.candidates, [4, 3, 0, 1, 2]);
        assert_eq!(decision.outcome, Outcome::StateAffinity);
        assert!(decision.promote(4), "promoting the leader is a no-op");
        assert_eq!(decision.candidates, [4, 3, 0, 1, 2]);
    }

    #[test]
    fn restriction_refreshes_a_stale_score_outcome() {
        let router = Arc::new(Router::new(fleet(3, AffinityBasis::Absolute)));
        let chain = (1..=20).collect::<Vec<u64>>();
        router.observe(0, &chain);
        let mut decision = router.route_prepared(1, &chain);
        assert_eq!(decision.outcome, Outcome::Overlap);
        assert!(decision.restrict_to(&[false, true, true]));
        assert_eq!(decision.overlap_blocks, 0);
        assert_eq!(decision.outcome, Outcome::RoundRobin);

        let _load = router.acquire(2, 1);
        let mut decision = router.route_prepared(1, &chain);
        assert!(decision.restrict_to(&[false, true, true]));
        assert_eq!(decision.candidates, [1, 2]);
        assert_eq!(decision.outcome, Outcome::Load);

        // Restricting onto the warm replica turns a load decision into overlap.
        let _busy = (0..20).map(|_| router.acquire(0, 1)).collect::<Vec<_>>();
        let mut decision = router.route_prepared(1, &chain);
        assert_ne!(decision.candidates[0], 0);
        assert!(decision.restrict_to(&[true, false, true]));
        assert_eq!(decision.candidates[0], 2);
        assert!(decision.restrict_to(&[true, false, false]));
        assert_eq!(decision.outcome, Outcome::Single);
    }

    #[test]
    fn promote_refreshes_stale_score_outcome() {
        let router = Arc::new(Router::new(fleet(3, AffinityBasis::Absolute)));
        let chain = (1..=20).collect::<Vec<u64>>();
        router.observe(0, &chain);
        let mut decision = router.route_prepared(1, &chain);
        assert_eq!(decision.candidates[0], 0);
        assert_eq!(decision.outcome, Outcome::Overlap);

        // Promoting a cold replica must not leave a stale Overlap outcome.
        assert!(decision.promote(1));
        assert_eq!(decision.candidates[0], 1);
        assert_eq!(decision.overlap_blocks, 0);
        assert_ne!(decision.outcome, Outcome::Overlap);
        assert_eq!(decision.outcome, Outcome::Load);

        // Promoting the warm replica back restores Overlap.
        assert!(decision.promote(0));
        assert_eq!(decision.overlap_blocks, 20);
        assert_eq!(decision.outcome, Outcome::Overlap);

        // Authority outcomes (StateAffinity, Exact) are preserved.
        decision.outcome = Outcome::Exact;
        assert!(decision.promote(1));
        assert_eq!(decision.outcome, Outcome::Exact);
    }

    #[test]
    fn route_eligible_skips_locality_walk_for_ineligible_upstreams() {
        let router = Router::new(fleet(3, AffinityBasis::Absolute));
        let chain = (1..=20).collect::<Vec<u64>>();
        router.observe(0, &chain);
        let (decision, _, _) = route_eligible_at(
            &router,
            &chain,
            SpeculationPreference::Neutral,
            &[false, true, true],
        );
        let ineligible = candidate(&decision, 0);
        assert_eq!(ineligible.overlap_blocks, 0);
        assert_eq!(ineligible.stale_blocks, 0);
        assert!(ineligible.overlap_ages_ms.is_empty());
    }

    #[test]
    fn responses_prompt_is_stable_across_per_turn_fields_and_key_order() {
        let router = Router::new(config());
        let instructions = "You are a coding agent. ".repeat(40);
        let first = serde_json::to_vec(&json!({
            "model": "m",
            "stream": true,
            "previous_response_id": "resp_1",
            "instructions": instructions,
            "tools": [{"type": "function", "name": "lookup", "parameters": {"b": 1, "a": 2}}],
            "input": [{"role": "user", "content": "first question ".repeat(20)}],
        }))
        .unwrap();
        let reordered = format!(
            r#"{{"input":[{{"content":{content},"role":"user"}}],"temperature":0.2,"max_output_tokens":99,"metadata":{{"turn":"7"}},"tools":[{{"parameters":{{"a":2,"b":1}},"name":"lookup","type":"function"}}],"previous_response_id":"resp_2","instructions":{instructions},"model":"m"}}"#,
            content = serde_json::to_string(&"first question ".repeat(20)).unwrap(),
            instructions = serde_json::to_string(&instructions).unwrap(),
        );
        let first_fingerprints = router.fingerprints(&first);
        assert!(first_fingerprints.len() > 4);
        assert_eq!(
            first_fingerprints,
            router.fingerprints(reordered.as_bytes())
        );

        let next_turn = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": instructions,
            "tools": [{"type": "function", "name": "lookup", "parameters": {"b": 1, "a": 2}}],
            "input": [
                {"role": "user", "content": "first question ".repeat(20)},
                {"role": "assistant", "content": "an answer"},
                {"role": "user", "content": "follow up"},
            ],
        }))
        .unwrap();
        let next = router.fingerprints(&next_turn);
        let shared = first_fingerprints.len() - 1;
        assert_eq!(next[..shared], first_fingerprints[..shared]);

        let other = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Different instructions.",
            "input": "first question",
        }))
        .unwrap();
        assert_ne!(router.fingerprints(&other)[0], first_fingerprints[0]);
    }

    #[test]
    fn completion_prompt_is_stable_across_sampling_fields_and_key_order() {
        let router = Router::new(config());
        let prompt = "def fibonacci(n):\n    ".repeat(30);
        let first = serde_json::to_vec(&json!({
            "model": "m",
            "stream": true,
            "temperature": 0.1,
            "max_tokens": 64,
            "prompt": prompt,
        }))
        .unwrap();
        let reordered = format!(
            r#"{{"prompt":{},"max_tokens":512,"model":"m","seed":9}}"#,
            serde_json::to_string(&prompt).unwrap()
        );
        let first_fingerprints = router.fingerprints(&first);
        assert!(first_fingerprints.len() > 4);
        assert_eq!(
            first_fingerprints,
            router.fingerprints(reordered.as_bytes())
        );

        let extended = serde_json::to_vec(&json!({
            "stream": false,
            "prompt": format!("{prompt}return fibonacci(n - 1)"),
            "model": "m",
        }))
        .unwrap();
        let extended = router.fingerprints(&extended);
        let shared = first_fingerprints.len() - 1;
        assert_eq!(extended[..shared], first_fingerprints[..shared]);

        // Token-id prompts canonicalize too.
        let ids = br#"{"model":"m","prompt":[1,2,3],"stream":true}"#;
        let ids_reordered = br#"{"stream":false,"prompt":[1,2,3],"model":"m"}"#;
        assert_eq!(router.fingerprints(ids), router.fingerprints(ids_reordered));
    }

    #[test]
    fn salted_fingerprints_isolate_distinct_principals() {
        let router = Router::new(config());
        let body = br#"{"model":"m","messages":[{"role":"user","content":"shared secret system prompt across tenants"}]}"#;
        let obj = serde_json::from_slice::<Value>(body)
            .unwrap()
            .as_object()
            .cloned();
        let unsalted = router.fingerprints_preparsed_with_salt(body, obj.as_ref(), None);
        let tenant_a =
            router.fingerprints_preparsed_with_salt(body, obj.as_ref(), Some(b"salt-tenant-a"));
        let tenant_b =
            router.fingerprints_preparsed_with_salt(body, obj.as_ref(), Some(b"salt-tenant-b"));
        assert!(!unsalted.is_empty());
        assert_ne!(unsalted, tenant_a);
        assert_ne!(tenant_a, tenant_b);
        // Same tenant stays deterministic.
        assert_eq!(
            tenant_a,
            router.fingerprints_preparsed_with_salt(body, obj.as_ref(), Some(b"salt-tenant-a"))
        );
    }

    #[test]
    fn sticky_until_saturated_keeps_warm_replica_below_tau_and_spills_above_tau() {
        let mut cfg = config();
        cfg.chunk_bytes = 64;
        let ext = RouterExtensions {
            route_policy: RoutePolicy::StickyUntilSaturated,
            saturation: SaturationConfig {
                // tau = 1000 tok/s * 10s = 10_000 uncached tokens
                peak_prefill_tps: vec![1_000.0, 1_000.0],
                max_ttft_penalty_ms: 10_000,
                affinity_threshold: 0.5,
                bottleneck: SaturationBottleneck::Prefill,
            },
            ..RouterExtensions::default()
        };
        let router = Arc::new(Router::with_extensions(cfg, ext));
        let body = serde_json::to_vec(&json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x".repeat(1024)}]
        }))
        .unwrap();
        let fps = router.fingerprints(&body);
        router.observe(0, &fps);

        // Below tau (5_000 <= 10_000): stays sticky on replica 0.
        let (mut guard_small, _) = router
            .acquire_gated_with_prefill(0, 2, 5_000, true)
            .unwrap();
        let (dec_sticky, _, _, extras_sticky) = router.route_eligible_with_runtime(
            body.len(),
            &fps,
            1,
            SpeculationPreference::Neutral,
            &[],
            &[],
            None,
            Instant::now(),
        );
        assert_eq!(dec_sticky.candidates[0], 0);
        assert_eq!(extras_sticky.saturation, SaturationOutcome::Sticky);

        // Push replica 0 above tau (5_000 + 8_000 = 13_000 > 10_000): must spill over to replica 1.
        let (guard_big, _) = router
            .acquire_gated_with_prefill(0, 4, 8_000, true)
            .unwrap();
        let (dec_spill, _, _, extras_spill) = router.route_eligible_with_runtime(
            body.len(),
            &fps,
            1,
            SpeculationPreference::Neutral,
            &[],
            &[],
            None,
            Instant::now(),
        );
        assert_eq!(dec_spill.candidates[0], 1);
        assert_eq!(
            extras_spill.saturation,
            SaturationOutcome::SaturatedSpillover
        );

        // Releasing prefill tokens at first streamed token brings replica 0 back below tau!
        guard_small.release_prefill_tokens();
        assert_eq!(router.prefill_tokens_inflight(0), 8_000);
        let (dec_recovered, _, _, extras_recovered) = router.route_eligible_with_runtime(
            body.len(),
            &fps,
            1,
            SpeculationPreference::Neutral,
            &[],
            &[],
            None,
            Instant::now(),
        );
        assert_eq!(dec_recovered.candidates[0], 0);
        assert_eq!(extras_recovered.saturation, SaturationOutcome::Sticky);
        drop(guard_big);
        drop(guard_small);
        assert_eq!(router.prefill_tokens_inflight(0), 0);
    }

    #[test]
    fn warmup_ramp_and_adaptive_penalties_steer_cold_and_error_traffic() {
        let ext = RouterExtensions {
            warmup_ramp_load_units: 8,
            adaptive_cost_mode: AdaptiveCostMode::Enforce,
            ..RouterExtensions::default()
        };
        let router = Router::with_extensions(config(), ext);
        let fps = vec![101, 102, 103, 104];

        // Cold request: replica 0 is ramping (1.0 -> +8 virtual load units), so replica 1 wins.
        let (dec_ramp, _, _, _) = router.route_eligible_with_runtime(
            1024,
            &fps,
            1,
            SpeculationPreference::Neutral,
            &[],
            &[1.0, 0.0],
            None,
            Instant::now(),
        );
        assert_eq!(dec_ramp.candidates[0], 1);

        // High error rate on warm replica 0 overrides modest prefix affinity.
        router.observe(0, &fps);
        let penalties = AdaptivePenalties {
            error_penalty: vec![8.0, 0.0],
            latency_penalty: vec![0.0, 0.0],
            marginal_cost_s: vec![Some(1.0), Some(1.0)],
            error_rate: vec![1.0, 0.0],
        };
        let (dec_err, _, _, extras_err) = router.route_eligible_with_runtime(
            1024,
            &fps,
            1,
            SpeculationPreference::Neutral,
            &[],
            &[],
            Some(&penalties),
            Instant::now(),
        );
        assert_eq!(dec_err.candidates[0], 1);
        assert_eq!(extras_err.adaptive_cost, AdaptiveCostOutcome::Moved);
    }

    #[test]
    fn p2c_cold_picker_activates_on_three_plus_healthy_cold_replicas() {
        let cfg = fleet(4, AffinityBasis::Relative);
        let ext = RouterExtensions {
            cold_picker: ColdPicker::P2c,
            ..RouterExtensions::default()
        };
        let router = Router::with_extensions(cfg, ext);
        let fps = vec![1, 2, 3, 4];
        let mut seen = std::collections::HashSet::new();
        for _ in 0..32 {
            let (dec, _, _, extras) = router.route_eligible_with_runtime(
                512,
                &fps,
                1,
                SpeculationPreference::Neutral,
                &[],
                &[],
                None,
                Instant::now(),
            );
            assert_eq!(extras.p2c, P2cOutcome::Selected);
            seen.insert(dec.candidates[0]);
        }
        assert!(
            seen.len() >= 2,
            "P2C should spread cold traffic across replicas"
        );
    }

    #[test]
    fn two_tier_l3_horizon_retains_discounted_affinity_after_l1_eviction() {
        let mut cfg = config();
        cfg.affinity_horizon = AffinityHorizonConfig {
            mode: AffinityHorizonMode::Enforce,
            source: Some(AffinityHorizonSource::Fill {
                capacity_tokens: vec![Some(100), Some(100)],
            }),
            l3_capacity_tokens: vec![Some(1_000), Some(1_000)],
            l3_affinity_weight: 0.5,
        };
        let router = Router::new(cfg);
        let t0 = Instant::now();
        let fps: Vec<u64> = (1..=8).collect();
        // Serve conversation on replica 0 at t0, then evict L1 (write 200 > 100) at t0+10s,
        // while still well inside L3 (200 < 1000).
        router.observe_at(0, &fps, Some(50), t0);
        router.observe_at(0, &[999], Some(200), t0 + Duration::from_secs(10));

        let (dec, _, _, _) = router.route_eligible_with_runtime(
            1024,
            &fps,
            1,
            SpeculationPreference::Neutral,
            &[],
            &[],
            None,
            t0 + Duration::from_secs(20),
        );
        // Replica 0 still gets discounted L3 affinity (8 * 0.5 = 4 blocks) and beats cold replica 1.
        assert_eq!(dec.candidates[0], 0);
        assert_eq!(dec.overlap_blocks, 4);
        // Journal replay invariant: overlap_blocks + stale_blocks == raw_overlap (4 + 4 == 8).
        assert_eq!(candidate(&dec, 0).stale_blocks, 4);
    }

    #[test]
    fn p2c_preserves_horizon_observation_and_speculation_prefer() {
        // 4 replicas: 0..2 have no speculation, 2..4 have MTP; horizon enforced.
        // On a cold request with PreferSpeculative, Prefer moves the winner to an MTP
        // replica; since only 2 MTP replicas exist, P2C skips rather than overriding Prefer,
        // and horizon_observation stays NoOverlap (not Moved).
        let mut cfg = fleet(4, AffinityBasis::Relative);
        cfg.affinity_horizon = AffinityHorizonConfig {
            mode: AffinityHorizonMode::Enforce,
            source: Some(AffinityHorizonSource::Static { seconds: 60 }),
            l3_capacity_tokens: Vec::new(),
            l3_affinity_weight: 0.5,
        };
        cfg.speculation_mode = SpeculationRouteMode::Prefer;
        cfg.speculation_profiles = vec![
            SpeculationProfile::Standard,
            SpeculationProfile::Standard,
            SpeculationProfile::Mtp,
            SpeculationProfile::Mtp,
        ];
        let ext = RouterExtensions {
            cold_picker: ColdPicker::P2c,
            ..RouterExtensions::default()
        };
        let router = Router::with_extensions(cfg, ext);
        let fps = vec![10, 20, 30, 40];
        let mut saw_moved = false;
        let mut saw_match = false;
        for _ in 0..16 {
            let (dec, spec, horizon, extras) = router.route_eligible_with_runtime(
                512,
                &fps,
                1,
                SpeculationPreference::Mtp,
                &[],
                &[],
                None,
                Instant::now(),
            );
            assert_eq!(horizon.outcome, "no_overlap");
            match spec.outcome {
                SpeculationRouteOutcome::Moved => saw_moved = true,
                SpeculationRouteOutcome::Match => saw_match = true,
                other => panic!("unexpected speculation outcome: {other:?}"),
            }
            assert!(
                dec.candidates[0] == 2 || dec.candidates[0] == 3,
                "PreferSpeculative must keep an MTP replica even with P2C enabled"
            );
            assert_eq!(extras.p2c, P2cOutcome::SkippedSmallFleet);
        }
        assert!(saw_moved && saw_match);
    }
}
