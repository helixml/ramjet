//! Idle-driven single-engine drain policy.
//!
//! Two resident TP4 engines draw roughly 800W on node06 whether or not they are
//! serving; an idle engine still holds its weights and KV arena, so its clocks
//! stay pinned and its memory keeps refreshing. Parking one engine during a
//! genuinely idle window recovers about half of that, and — unlike stopping
//! both — it costs nothing at the first request, because the surviving replica
//! is already warm.
//!
//! This module owns only the *decision*. It deliberately does not stop
//! anything: the load balancer sits in the production request path and must not
//! hold a Docker socket, which is root-equivalent on the host. Instead the
//! policy publishes a desired running state per upstream, and a separately
//! privileged actor converges the containers onto it. The load balancer keeps
//! the authority it already has — which replicas it will route to — and nothing
//! more.
//!
//! The state machine is intentionally asymmetric. Draining is slow, bounded by
//! a cooldown, and refuses to cross the warm floor. Resuming is immediate and
//! bypasses every rate limit, because the failure that matters is being short
//! of capacity when traffic arrives, not parking an engine a few seconds late.

use std::time::Duration;

/// How far the policy is permitted to act on its own conclusions.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IdleDrainMode {
    /// Disabled. Every upstream stays warm and no intent is published.
    #[default]
    Off,
    /// Evaluate and publish intent, but never fence an upstream from routing.
    ///
    /// This is the safe way to qualify the policy against real traffic: the
    /// exported state shows what it *would* have parked without any serving
    /// consequence if the idle threshold turns out to be badly tuned.
    Observe,
    /// Evaluate, publish intent, and fence drained upstreams from routing.
    Drain,
}

impl IdleDrainMode {
    /// Returns the stable metric/log label for this mode.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Drain => "drain",
        }
    }

    /// Whether the policy is permitted to withhold an upstream from routing.
    #[must_use]
    pub fn fences_routing(self) -> bool {
        matches!(self, Self::Drain)
    }

    /// Whether the policy evaluates at all.
    #[must_use]
    pub fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// What makes a replica releasable.
///
/// These are different products, not two tunings of one. Fleet idleness is a
/// statement about the whole deployment and is safe by construction: nothing
/// is running anywhere, so parking costs nothing. Utilization is a statement
/// about one replica while the fleet keeps serving, which trades burst
/// headroom and cache residency for power.
///
/// Fleet idleness is the default because it cannot make serving worse. It is
/// also, on a box whose traffic never stops, a policy that never fires: node06
/// measured a longest quiet gap of 20 seconds against a 900-second window
/// while six of eight GPUs sat at 0% utilization drawing about 620W. That is
/// the case [`IdleDrainRelease::Utilization`] exists for.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IdleDrainRelease {
    /// Release only when no replica has served anything for the idle window.
    #[default]
    FleetIdle,
    /// Release a replica that has been individually quiet, even while its
    /// peers are busy.
    Utilization,
}

impl IdleDrainRelease {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FleetIdle => "fleet_idle",
            Self::Utilization => "utilization",
        }
    }
}

/// Tuning for [`IdleDrainPolicy`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdleDrainConfig {
    pub mode: IdleDrainMode,
    pub release: IdleDrainRelease,
    /// Quiet period before the fleet is considered idle.
    pub idle_after: Duration,
    /// Serving replicas that must always remain warm. Clamped to at least one.
    pub min_warm: usize,
    /// Minimum spacing between drain transitions, to stop the policy flapping
    /// around the idle threshold. Never applies to resuming.
    pub cooldown: Duration,
    /// How long a fenced upstream must sit at zero inflight before it is
    /// reported safe to stop. This covers requests already dispatched when the
    /// fence was applied.
    pub drain_grace: Duration,
    /// How long one replica must sit at zero inflight before
    /// [`IdleDrainRelease::Utilization`] will release it. Unused under
    /// [`IdleDrainRelease::FleetIdle`].
    pub upstream_idle_after: Duration,
    /// Mean in-flight requests per serving replica at or above which every
    /// parked replica is resumed.
    ///
    /// Under utilization release this replaces "any request resumes
    /// everything", which is meaningless when requests never stop. It is also
    /// the anti-flap invariant: a release is refused when it would push the
    /// remaining replicas to or past this level, so the policy can never park
    /// a replica that the very next tick would have to wake.
    pub resume_load_per_replica: usize,
}

impl Default for IdleDrainConfig {
    fn default() -> Self {
        Self {
            mode: IdleDrainMode::Off,
            release: IdleDrainRelease::FleetIdle,
            idle_after: Duration::from_mins(15),
            min_warm: 1,
            cooldown: Duration::from_mins(5),
            drain_grace: Duration::from_secs(30),
            upstream_idle_after: Duration::from_mins(5),
            resume_load_per_replica: 4,
        }
    }
}

impl IdleDrainConfig {
    /// The effective warm floor. At least one replica must always serve, so a
    /// configured zero is treated as one rather than rejected.
    #[must_use]
    pub fn effective_min_warm(&self) -> usize {
        self.min_warm.max(1)
    }
}

/// What the policy currently believes about one upstream.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UpstreamDrainState {
    /// Serving normally.
    #[default]
    Warm,
    /// Fenced from new routing, still finishing in-flight work.
    Draining,
    /// Fenced and quiet. Safe for the privileged actor to stop.
    Drained,
}

impl UpstreamDrainState {
    /// Returns the stable metric/log label for this state.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Draining => "draining",
            Self::Drained => "drained",
        }
    }

    /// Numeric encoding for the exported gauge.
    #[must_use]
    pub fn code(self) -> f64 {
        match self {
            Self::Warm => 0.0,
            Self::Draining => 1.0,
            Self::Drained => 2.0,
        }
    }

    /// Whether this state withholds the upstream from routing.
    #[must_use]
    pub fn fenced(self) -> bool {
        matches!(self, Self::Draining | Self::Drained)
    }
}

/// A single upstream's observed condition, sampled by the caller.
#[derive(Clone, Copy, Debug)]
pub struct UpstreamObservation {
    /// Health as the probe and reliability guards see it, ignoring any drain.
    pub healthy: bool,
    /// Requests currently dispatched to this upstream.
    pub inflight: usize,
    /// Whether the engine's weights are resident so it can absorb routed
    /// work. A replica the policy wants warm may still be parked, waking, or
    /// in an unknown sleep state, and is fenced from routing until it wakes;
    /// it is intended capacity, not serving capacity.
    pub awake: bool,
}

/// The policy's published conclusion for one upstream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UpstreamIntent {
    pub state: UpstreamDrainState,
    /// Whether routing should currently withhold this upstream. Always false in
    /// [`IdleDrainMode::Observe`], even while the state machine advances.
    pub fenced: bool,
    /// Whether the privileged actor should keep this engine running. The actor
    /// converges on this: stop when false and `safe_to_stop`, start when true.
    pub desired_running: bool,
    /// Whether the upstream is fenced and quiet, so stopping it now cannot
    /// interrupt a request the load balancer already dispatched.
    pub safe_to_stop: bool,
}

impl UpstreamIntent {
    fn warm() -> Self {
        Self {
            state: UpstreamDrainState::Warm,
            fenced: false,
            desired_running: true,
            safe_to_stop: false,
        }
    }
}

/// The outcome of one [`IdleDrainPolicy::tick`].
#[derive(Clone, Debug, PartialEq)]
pub struct IdleDrainDecision {
    /// Mean in-flight requests across serving replicas, the utilization
    /// trigger's decision input. Exported so a deployment can tune
    /// `resume_load_per_replica` from observed pressure instead of guesswork.
    pub load_per_serving_replica: usize,
    pub upstreams: Vec<UpstreamIntent>,
    /// Upstreams whose state changed during this tick, for transition metrics.
    pub transitions: Vec<(usize, UpstreamDrainState)>,
    /// Whether the fleet is currently inside its idle window.
    pub idle: bool,
}

impl IdleDrainDecision {
    /// Number of upstreams the policy currently wants left running.
    #[must_use]
    pub fn desired_running(&self) -> usize {
        self.upstreams
            .iter()
            .filter(|intent| intent.desired_running)
            .count()
    }
}

/// Idle-driven drain decisions for a fixed set of upstreams.
///
/// The caller drives this: it records request activity, then ticks the policy
/// with a fresh observation of every upstream. Time is supplied as a monotonic
/// millisecond counter so the state machine stays deterministic under test.
#[derive(Debug)]
pub struct IdleDrainPolicy {
    config: IdleDrainConfig,
    states: Vec<UpstreamDrainState>,
    /// When each fenced upstream last reported non-zero inflight, used to apply
    /// the drain grace period.
    busy_since_ms: Vec<u64>,
    /// When each upstream last reported non-zero inflight, tracked for every
    /// replica rather than only fenced ones. This is the utilization release's
    /// evidence, so it must keep accruing while the replica is serving
    /// normally.
    idle_since_ms: Vec<u64>,
    last_activity_ms: u64,
    last_tick_ms: u64,
    last_drain_transition_ms: Option<u64>,
    /// Warm-floor group of each upstream. Replicas serving different models
    /// are not interchangeable, so the floor and utilization pressure hold
    /// per group.
    groups: Vec<usize>,
    /// Whether each upstream supports engine parking; an upstream whose engine
    /// returns 404/405/501 for sleep endpoints is marked non-parkable so the
    /// policy stops fencing it.
    parkable: Vec<bool>,
}

impl IdleDrainPolicy {
    /// Creates a policy for `upstreams` replicas, all initially warm.
    ///
    /// # Panics
    ///
    /// Panics if `upstreams` is zero; the router always has at least one.
    #[must_use]
    pub fn new(config: IdleDrainConfig, upstreams: usize, now_ms: u64) -> Self {
        assert!(upstreams > 0, "idle drain needs an upstream");
        Self {
            config,
            states: vec![UpstreamDrainState::Warm; upstreams],
            busy_since_ms: vec![now_ms; upstreams],
            idle_since_ms: vec![now_ms; upstreams],
            last_activity_ms: now_ms,
            last_tick_ms: now_ms,
            last_drain_transition_ms: None,
            groups: vec![0; upstreams],
            parkable: vec![true; upstreams],
        }
    }

    /// Applies the warm floor per group instead of fleet-wide, for fleets
    /// whose replicas serve different models. `groups[i]` is upstream `i`'s
    /// group; a missing entry joins group zero.
    #[must_use]
    pub fn with_groups(mut self, groups: &[usize]) -> Self {
        for (index, group) in self.groups.iter_mut().enumerate() {
            *group = groups.get(index).copied().unwrap_or(0);
        }
        self
    }

    #[must_use]
    pub fn config(&self) -> &IdleDrainConfig {
        &self.config
    }

    /// Records that the fleet served a request. Any activity resumes every
    /// parked upstream on the next tick, regardless of cooldown.
    pub fn observe_activity(&mut self, now_ms: u64) {
        self.last_activity_ms = self.last_activity_ms.max(now_ms);
    }

    /// Marks whether `upstream` can be parked by the engine actuator.
    /// Marking an upstream non-parkable immediately restores it to `Warm` so
    /// it is never left fenced.
    pub fn set_parkable(&mut self, upstream: usize, parkable: bool) {
        if let Some(slot) = self.parkable.get_mut(upstream) {
            *slot = parkable;
        }
        if !parkable && let Some(state) = self.states.get_mut(upstream) {
            *state = UpstreamDrainState::Warm;
        }
    }

    /// Highest monotonic tick timestamp observed so far.
    #[must_use]
    pub fn last_tick_ms(&self) -> u64 {
        self.last_tick_ms
    }

    /// Highest activity timestamp observed so far.
    #[must_use]
    pub fn last_activity_ms(&self) -> u64 {
        self.last_activity_ms
    }

    /// Current state of one upstream, if it exists.
    #[must_use]
    pub fn state(&self, upstream: usize) -> Option<UpstreamDrainState> {
        self.states.get(upstream).copied()
    }

    /// Re-evaluates the policy against a fresh observation of every upstream.
    ///
    /// `observations` must be indexed by upstream. Any upstream missing from
    /// the slice is treated as unhealthy and busy, which is the conservative
    /// reading: it can neither be counted as warm nor be declared safe to stop.
    pub fn tick(&mut self, now_ms: u64, observations: &[UpstreamObservation]) -> IdleDrainDecision {
        self.last_tick_ms = self.last_tick_ms.max(now_ms);
        let previous = self.states.clone();

        if !self.config.mode.enabled() {
            self.states.fill(UpstreamDrainState::Warm);
            return self.decide(now_ms, observations, &previous, false);
        }

        self.record_upstream_activity(now_ms, observations);

        let idle = self.fleet_idle(now_ms, observations);
        match self.config.release {
            IdleDrainRelease::FleetIdle => {
                if idle {
                    self.advance_drain(now_ms, observations);
                } else {
                    // Resume is unconditional and immediate. It deliberately
                    // ignores the cooldown: arriving traffic must never wait
                    // on a rate limit that exists only to stop the policy
                    // flapping while quiet.
                    self.states.fill(UpstreamDrainState::Warm);
                }
            }
            IdleDrainRelease::Utilization => {
                self.advance_utilization(now_ms, observations);
            }
        }
        // Checked on every tick, including quiet ones. A replica parked while
        // the fleet was healthy can be left below the floor later by an
        // unrelated failure of the replica that stayed warm; waiting for
        // traffic to notice would leave the fleet with nothing serving through
        // the whole idle window.
        self.restore_warm_floor(now_ms, observations);

        self.decide(now_ms, observations, &previous, idle)
    }

    /// Stamps the last moment each replica had work, for the utilization
    /// release's per-replica quiet measurement.
    fn record_upstream_activity(&mut self, now_ms: u64, observations: &[UpstreamObservation]) {
        for (index, since) in self.idle_since_ms.iter_mut().enumerate() {
            let inflight = observations
                .get(index)
                .map_or(usize::MAX, |observation| observation.inflight);
            if inflight > 0 {
                *since = now_ms;
            }
        }
    }

    /// Releases individually quiet replicas while the fleet keeps serving.
    ///
    /// Resume and anti-flap load pressure are evaluated per warm-floor group
    /// (`self.groups`) so unrelated models neither dilute each other's load
    /// nor wake each other's idle replicas.
    fn advance_utilization(&mut self, now_ms: u64, observations: &[UpstreamObservation]) {
        self.promote_drained(now_ms, observations);

        // Resume any group whose serving replicas reached the resume load
        // threshold. Only groups with fenced replicas that actually resume
        // stamp the drain cooldown so an all-warm busy model does not suppress
        // parking on an unrelated idle model.
        let mut resumed_any = false;
        for upstream in 0..self.states.len() {
            let group = self.groups[upstream];
            if self.states[upstream].fenced()
                && self.group_load_per_serving_replica(group, observations)
                    >= self.config.resume_load_per_replica
            {
                self.states[upstream] = UpstreamDrainState::Warm;
                resumed_any = true;
            }
        }
        if resumed_any {
            self.last_drain_transition_ms = Some(now_ms);
            return;
        }

        if !self.cooldown_elapsed(now_ms) {
            return;
        }
        if let Some(target) = self.select_quietest(now_ms, observations) {
            self.states[target] = UpstreamDrainState::Draining;
            self.busy_since_ms[target] = now_ms;
            self.last_drain_transition_ms = Some(now_ms);
        }
    }

    /// Maximum per-group mean in-flight requests across serving replicas.
    ///
    /// In single-group fleets this is identical to fleet-wide mean inflight;
    /// in multi-model fleets it reflects the hottest model group rather than
    /// diluting pressure across unrelated models.
    fn load_per_serving_replica(&self, observations: &[UpstreamObservation]) -> usize {
        self.groups
            .iter()
            .copied()
            .map(|group| self.group_load_per_serving_replica(group, observations))
            .max()
            .unwrap_or(0)
    }

    /// Mean in-flight requests across serving replicas in `group`.
    fn group_load_per_serving_replica(
        &self,
        group: usize,
        observations: &[UpstreamObservation],
    ) -> usize {
        let serving = self.group_serving_count_by_group(group, observations);
        if serving == 0 {
            return usize::MAX;
        }
        self.group_serving_inflight(group, observations)
            .div_ceil(serving)
    }

    /// What `group`'s mean load would become if one more replica were released.
    fn group_projected_load_after_release(
        &self,
        group: usize,
        observations: &[UpstreamObservation],
    ) -> usize {
        let remaining = self
            .group_serving_count_by_group(group, observations)
            .saturating_sub(1);
        if remaining == 0 {
            return usize::MAX;
        }
        self.group_serving_inflight(group, observations)
            .div_ceil(remaining)
    }

    fn group_serving_inflight(&self, group: usize, observations: &[UpstreamObservation]) -> usize {
        (0..self.states.len())
            .filter(|index| self.groups[*index] == group && self.serving(*index, observations))
            .filter_map(|index| observations.get(index))
            .map(|observation| observation.inflight)
            .sum()
    }

    /// Picks the replica that has been quiet longest, and only if it is quiet
    /// enough to qualify and releasing it keeps its model group below the
    /// resume load threshold.
    ///
    /// This deliberately does not reuse [`Self::select_target`]. That helper
    /// picks the highest-indexed healthy replica, which is correct when the
    /// fleet is idle because every replica is equally idle by definition.
    /// Under this trigger the highest-indexed replica may be the *only* one
    /// serving traffic — on node06 it is — so selecting by index would park
    /// the engine holding the entire workload.
    fn select_quietest(&self, now_ms: u64, observations: &[UpstreamObservation]) -> Option<usize> {
        let threshold_ms = duration_to_ms(self.config.upstream_idle_after);
        self.states
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                let group = self.groups[*index];
                self.parkable[*index]
                    && self.serving(*index, observations)
                    && observations[*index].inflight == 0
                    && self.releasable(*index, observations)
                    && self.group_load_per_serving_replica(group, observations)
                        < self.config.resume_load_per_replica
                    && self.group_projected_load_after_release(group, observations)
                        < self.config.resume_load_per_replica
            })
            .map(|(index, _)| (index, now_ms.saturating_sub(self.idle_since_ms[index])))
            .filter(|(_, quiet_ms)| *quiet_ms >= threshold_ms)
            .max_by_key(|(index, quiet_ms)| (*quiet_ms, *index))
            .map(|(index, _)| index)
    }

    /// The fleet is idle when nothing is in flight anywhere *and* the quiet
    /// period has elapsed. In-flight work on a parked replica counts: a drained
    /// engine that is still finishing a request has not gone quiet yet.
    fn fleet_idle(&self, now_ms: u64, observations: &[UpstreamObservation]) -> bool {
        let any_inflight = observations
            .iter()
            .any(|observation| observation.inflight > 0);
        if any_inflight {
            return false;
        }
        let idle_after_ms = duration_to_ms(self.config.idle_after);
        now_ms.saturating_sub(self.last_activity_ms) >= idle_after_ms
    }

    fn advance_drain(&mut self, now_ms: u64, observations: &[UpstreamObservation]) {
        self.promote_drained(now_ms, observations);

        let warm_serving = self.warm_serving_count(observations);
        let min_warm = self.config.effective_min_warm();
        if warm_serving <= min_warm {
            return;
        }
        if !self.cooldown_elapsed(now_ms) {
            return;
        }
        // Only ever park one replica per cooldown window. Fleet size here is
        // two, but stepping one at a time keeps the warm floor safe for any
        // cardinality without a second guard.
        if let Some(target) = self.select_target(observations) {
            self.states[target] = UpstreamDrainState::Draining;
            self.busy_since_ms[target] = now_ms;
            self.last_drain_transition_ms = Some(now_ms);
        }
    }

    /// Un-parks healthy fenced replicas until the warm floor is met again.
    ///
    /// The drain decision is only ever correct for the health it was made
    /// under. If the replica that stayed warm later fails, a previously safe
    /// park becomes a fleet with too little capacity, so the floor is
    /// re-established here rather than waiting for the next request. Like every
    /// other move toward capacity this ignores the cooldown.
    ///
    /// Restoring cannot conjure capacity that does not exist: an unhealthy
    /// parked replica is skipped, because un-fencing it would only advertise a
    /// replica that still cannot serve.
    ///
    /// The floor counts *intended* capacity: a healthy replica the policy
    /// already wants warm counts even while its engine is still waking, so a
    /// slow wake does not cascade into waking every parked replica. It holds
    /// per warm-floor group.
    fn restore_warm_floor(&mut self, now_ms: u64, observations: &[UpstreamObservation]) {
        let min_warm = self.config.effective_min_warm();
        let healthy = |index: usize| {
            observations
                .get(index)
                .is_some_and(|observation| observation.healthy)
        };
        for upstream in 0..self.states.len() {
            let group = self.groups[upstream];
            loop {
                let intended = (0..self.states.len())
                    .filter(|index| {
                        self.groups[*index] == group
                            && !self.states[*index].fenced()
                            && healthy(*index)
                    })
                    .count();
                if intended >= min_warm {
                    break;
                }
                let Some(restore) = (0..self.states.len()).find(|index| {
                    self.groups[*index] == group && self.states[*index].fenced() && healthy(*index)
                }) else {
                    break;
                };
                self.states[restore] = UpstreamDrainState::Warm;
                // Spaced like a drain transition so a flapping peer cannot
                // drive a park/un-park cycle every tick.
                self.last_drain_transition_ms = Some(now_ms);
            }
        }
    }

    /// Moves fenced upstreams from `Draining` to `Drained` once they have been
    /// quiet for the grace period.
    fn promote_drained(&mut self, now_ms: u64, observations: &[UpstreamObservation]) {
        for (index, state) in self.states.iter_mut().enumerate() {
            if *state != UpstreamDrainState::Draining {
                continue;
            }
            let inflight = observations
                .get(index)
                .map_or(usize::MAX, |observation| observation.inflight);
            if inflight > 0 {
                self.busy_since_ms[index] = now_ms;
                continue;
            }
            let grace_ms = duration_to_ms(self.config.drain_grace);
            if now_ms.saturating_sub(self.busy_since_ms[index]) >= grace_ms {
                *state = UpstreamDrainState::Drained;
            }
        }
    }

    /// Replicas that are healthy, not parked by the policy, and awake. An
    /// unhealthy replica never counts toward the warm floor, so the policy
    /// cannot park its way down to a fleet that only looks safe on paper; nor
    /// does one whose engine is still asleep or waking, because routing fences
    /// it until its weights are resident.
    fn warm_serving_count(&self, observations: &[UpstreamObservation]) -> usize {
        (0..self.states.len())
            .filter(|index| self.serving(*index, observations))
            .count()
    }

    fn serving(&self, index: usize, observations: &[UpstreamObservation]) -> bool {
        !self.states[index].fenced()
            && observations
                .get(index)
                .is_some_and(|observation| observation.healthy && observation.awake)
    }

    /// Serving replicas in `group`.
    fn group_serving_count_by_group(
        &self,
        group: usize,
        observations: &[UpstreamObservation],
    ) -> usize {
        (0..self.states.len())
            .filter(|index| self.groups[*index] == group)
            .filter(|index| self.serving(*index, observations))
            .count()
    }

    /// Serving replicas in `upstream`'s warm-floor group.
    fn group_serving_count(&self, upstream: usize, observations: &[UpstreamObservation]) -> usize {
        self.group_serving_count_by_group(self.groups[upstream], observations)
    }

    /// Whether parking `upstream` keeps its group above the warm floor.
    fn releasable(&self, upstream: usize, observations: &[UpstreamObservation]) -> bool {
        self.group_serving_count(upstream, observations) > self.config.effective_min_warm()
    }

    /// Picks the highest-indexed healthy warm replica. Deterministic selection
    /// keeps the same engine parked across ticks instead of alternating, which
    /// would defeat the point by cold-starting both.
    fn select_target(&self, observations: &[UpstreamObservation]) -> Option<usize> {
        self.states
            .iter()
            .enumerate()
            .rev()
            .find(|(index, _)| {
                self.parkable[*index]
                    && self.serving(*index, observations)
                    && self.releasable(*index, observations)
            })
            .map(|(index, _)| index)
    }

    fn cooldown_elapsed(&self, now_ms: u64) -> bool {
        let cooldown_ms = duration_to_ms(self.config.cooldown);
        self.last_drain_transition_ms
            .is_none_or(|last| now_ms.saturating_sub(last) >= cooldown_ms)
    }

    fn decide(
        &mut self,
        now_ms: u64,
        observations: &[UpstreamObservation],
        previous: &[UpstreamDrainState],
        idle: bool,
    ) -> IdleDrainDecision {
        let fences = self.config.mode.fences_routing();
        let upstreams = self
            .states
            .iter()
            .enumerate()
            .map(|(index, state)| {
                if *state == UpstreamDrainState::Warm {
                    return UpstreamIntent::warm();
                }
                let quiet = observations
                    .get(index)
                    .is_some_and(|observation| observation.inflight == 0);
                UpstreamIntent {
                    state: *state,
                    fenced: fences,
                    desired_running: false,
                    // Only a fully drained, quiet replica may be stopped. In
                    // observe mode nothing is fenced, so stopping it would cut
                    // live traffic — withhold the signal entirely.
                    safe_to_stop: fences && *state == UpstreamDrainState::Drained && quiet,
                }
            })
            .collect();

        let transitions = self
            .states
            .iter()
            .enumerate()
            .filter(|(index, state)| previous.get(*index) != Some(*state))
            .map(|(index, state)| (index, *state))
            .collect();

        // A resumed replica starts a fresh quiet measurement. Its pre-park
        // quiet time described a replica that was then parked; carrying it over
        // would make it immediately re-eligible for utilization release.
        //
        // The cooldown is deliberately *not* cleared here, even when every
        // replica is warm again: resume paths stamp it precisely to space the
        // next park, and it expires on its own.
        for (index, state) in self.states.iter().enumerate() {
            if *state == UpstreamDrainState::Warm
                && previous
                    .get(index)
                    .is_some_and(|previous| previous.fenced())
            {
                self.idle_since_ms[index] = now_ms;
            }
        }

        IdleDrainDecision {
            load_per_serving_replica: self.load_per_serving_replica(observations),
            upstreams,
            transitions,
            idle,
        }
    }
}

fn duration_to_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod utilization_tests {
    use super::*;

    /// The node06 shape: four replicas, all traffic on the last one.
    fn node06_config() -> IdleDrainConfig {
        IdleDrainConfig {
            mode: IdleDrainMode::Drain,
            release: IdleDrainRelease::Utilization,
            idle_after: Duration::from_mins(15),
            min_warm: 1,
            cooldown: Duration::from_mins(5),
            drain_grace: Duration::from_secs(30),
            upstream_idle_after: Duration::from_mins(5),
            resume_load_per_replica: 4,
        }
    }

    fn observations(inflight: &[usize]) -> Vec<UpstreamObservation> {
        inflight
            .iter()
            .map(|inflight| UpstreamObservation {
                healthy: true,
                inflight: *inflight,
                awake: true,
            })
            .collect()
    }

    #[test]
    fn the_only_serving_replica_is_never_the_one_parked() {
        // The hazard this trigger introduces. Fleet-idle release picks the
        // highest-indexed replica because when nothing is running they are
        // interchangeable. On node06 the highest-indexed replica is the one
        // holding the entire workload, so index-based selection would park
        // production and leave three idle engines warm.
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0);
        let busy = observations(&[0, 0, 0, 2]);
        let mut now = 0;
        for _ in 0..40 {
            now += 30_000;
            let decision = policy.tick(now, &busy);
            assert!(
                decision.upstreams[3].desired_running,
                "the serving replica must stay running at t={now}"
            );
        }
        // ...and one of the genuinely quiet replicas was released instead.
        let parked = (0..4)
            .filter(|index| !policy.tick(now, &busy).upstreams[*index].desired_running)
            .count();
        assert!(parked > 0, "a quiet replica should have been released");
    }

    /// Two replicas: 0 serves steadily, 1 is quiet.
    fn released_pair(config: IdleDrainConfig) -> (IdleDrainPolicy, u64) {
        let mut policy = IdleDrainPolicy::new(config, 2, 0);
        let now = 310_000;
        let decision = policy.tick(now, &observations(&[1, 0]));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Draining);
        (policy, now)
    }

    #[test]
    fn the_cooldown_survives_a_load_resume_that_leaves_every_replica_warm() {
        let (mut policy, mut now) = released_pair(node06_config());
        // A spike resumes everything and stamps the cooldown.
        now += 10_000;
        let decision = policy.tick(now, &observations(&[8, 0]));
        assert_eq!(decision.desired_running(), 2);
        // Load falls back. Before the fix the all-warm tick wiped the
        // cooldown and the stale quiet stamp re-released replica 1 at once.
        for _ in 0..9 {
            now += 30_000;
            let decision = policy.tick(now, &observations(&[1, 0]));
            assert_eq!(
                decision.desired_running(),
                2,
                "replica 1 re-parked inside the cooldown at t={now}"
            );
        }
        // Once both the cooldown and a fresh quiet window have elapsed it may
        // park again.
        now += 5 * 60_000;
        let decision = policy.tick(now, &observations(&[1, 0]));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Draining);
    }

    #[test]
    fn a_resumed_replica_restarts_its_quiet_window() {
        // No cooldown, so only the per-replica quiet window gates re-release.
        let config = IdleDrainConfig {
            cooldown: Duration::ZERO,
            ..node06_config()
        };
        let (mut policy, mut now) = released_pair(config);
        now += 10_000;
        policy.tick(now, &observations(&[8, 0]));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Warm));
        let resumed = now;
        while now < resumed + 290_000 {
            now += 10_000;
            let decision = policy.tick(now, &observations(&[1, 0]));
            assert!(
                decision.upstreams[1].desired_running,
                "pre-park quiet time must not carry over (t={now})"
            );
        }
        now = resumed + 300_000;
        policy.tick(now, &observations(&[1, 0]));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Draining));
    }

    #[test]
    fn a_replica_that_is_not_awake_is_not_serving_capacity() {
        // Replica 0 is warm by policy but its engine is still waking, so it is
        // fenced from routing. Releasing 1 would leave nothing serving, and its
        // load must not be averaged over a replica that cannot take any.
        let mut policy = IdleDrainPolicy::new(node06_config(), 2, 0);
        let mut observed = observations(&[0, 3]);
        observed[0].awake = false;
        let decision = policy.tick(310_000, &observed);
        assert_eq!(decision.desired_running(), 2);
        assert_eq!(decision.load_per_serving_replica, 3);
    }

    #[test]
    fn a_quiet_replica_is_released_while_its_peers_keep_serving() {
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0);
        let busy = observations(&[0, 0, 0, 2]);
        let decision = policy.tick(310_000, &busy);
        assert_eq!(
            decision.desired_running(),
            3,
            "exactly one replica parks per cooldown window"
        );
        assert!(decision.upstreams[3].desired_running);
    }

    #[test]
    fn a_replica_quiet_for_less_than_its_window_is_not_released() {
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0);
        let decision = policy.tick(299_000, &observations(&[0, 0, 0, 2]));
        assert_eq!(decision.desired_running(), 4);
    }

    #[test]
    fn load_pressure_resumes_every_parked_replica() {
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0);
        let quiet = observations(&[0, 0, 0, 2]);
        let mut now = 310_000;
        policy.tick(now, &quiet);
        now += 310_000;
        policy.tick(now, &quiet);
        assert!(policy.tick(now, &quiet).desired_running() < 4);

        // A burst lands on what is left. Resume ignores the cooldown.
        now += 1_000;
        let burst = observations(&[0, 0, 0, 12]);
        let decision = policy.tick(now, &burst);
        assert_eq!(
            decision.desired_running(),
            4,
            "load pressure must restore the whole fleet"
        );
    }

    #[test]
    fn a_release_that_would_immediately_trigger_resume_is_refused() {
        // Anti-flap. With two serving replicas carrying 6 requests, releasing
        // one leaves the other at 6 >= the resume threshold of 4, so the very
        // next tick would wake it again. Each cycle costs a full weight
        // transfer both ways, which is strictly worse than never parking.
        let mut config = node06_config();
        config.min_warm = 1;
        let mut policy = IdleDrainPolicy::new(config, 2, 0);
        let decision = policy.tick(310_000, &observations(&[0, 6]));
        assert_eq!(
            decision.desired_running(),
            2,
            "parking here would oscillate, so it must not happen"
        );
    }

    #[test]
    fn the_warm_floor_still_bounds_utilization_release() {
        let mut config = node06_config();
        config.min_warm = 3;
        let mut policy = IdleDrainPolicy::new(config, 4, 0);
        let quiet = observations(&[0, 0, 0, 0]);
        let mut now = 0;
        for _ in 0..20 {
            now += 310_000;
            policy.tick(now, &quiet);
        }
        assert_eq!(policy.tick(now, &quiet).desired_running(), 3);
    }

    #[test]
    fn an_unhealthy_quiet_replica_is_not_released() {
        // It is quiet because it is broken, not because it is spare. Parking
        // it would report a deliberate fence over a failure.
        let mut policy = IdleDrainPolicy::new(node06_config(), 2, 0);
        let sick = vec![
            UpstreamObservation {
                healthy: false,
                inflight: 0,
                awake: true,
            },
            UpstreamObservation {
                healthy: true,
                inflight: 1,
                awake: true,
            },
        ];
        let decision = policy.tick(310_000, &sick);
        assert!(decision.upstreams[0].desired_running);
    }

    #[test]
    fn a_replica_that_becomes_busy_restarts_its_quiet_measurement() {
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0);
        // Quiet for most of the window, then serves one request.
        policy.tick(290_000, &observations(&[0, 0, 0, 2]));
        policy.tick(295_000, &observations(&[1, 0, 0, 2]));
        // Past the original deadline, but its clock restarted at 295s.
        let decision = policy.tick(400_000, &observations(&[0, 0, 0, 2]));
        assert!(
            decision.upstreams[0].desired_running,
            "serving a request must restart the quiet window"
        );
    }

    #[test]
    fn fleet_idle_release_is_unchanged_by_the_new_trigger() {
        let mut config = node06_config();
        config.release = IdleDrainRelease::FleetIdle;
        let mut policy = IdleDrainPolicy::new(config, 4, 0);
        // Individually quiet replicas, but the fleet is not idle: fleet-idle
        // release must still refuse to park anything.
        let decision = policy.tick(910_000, &observations(&[0, 0, 0, 2]));
        assert_eq!(decision.desired_running(), 4);
    }

    #[test]
    fn utilization_load_and_resume_are_evaluated_per_model_group() {
        // Group 0: replicas 0, 1 (model A). Group 1: replicas 2, 3 (model B).
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0).with_groups(&[0, 0, 1, 1]);
        let mut now = 310_000;
        // Release one quiet replica from group 1, then one from group 0.
        policy.tick(now, &observations(&[1, 0, 1, 0]));
        assert_eq!(policy.state(3), Some(UpstreamDrainState::Draining));
        now += 310_000;
        policy.tick(now, &observations(&[1, 0, 1, 0]));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Draining));
        assert_eq!(policy.state(3), Some(UpstreamDrainState::Drained));

        // Model A gets 4 inflight requests on its sole serving replica (replica 0).
        // Fleet-wide average across 2 serving replicas (0 and 2) would be 4/2 = 2 < 4,
        // which previously failed to wake replica 1! Per-group average for group 0 is
        // 4/1 = 4 >= 4, so replica 1 must resume while group 1's replica 3 stays drained.
        now += 1_000;
        let decision = policy.tick(now, &observations(&[4, 0, 0, 0]));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Warm);
        assert_eq!(decision.upstreams[3].state, UpstreamDrainState::Drained);
    }

    #[test]
    fn utilization_anti_flap_and_parking_work_per_model_group() {
        // Group 0: replicas 0, 1 (model A) carrying 6 requests on replica 0 ->
        // projected load after releasing replica 1 would be 6 >= 4 (must NOT release).
        // Group 1: replicas 2, 3 (model B) completely idle -> MUST still be allowed
        // to release replica 3 even though group 0 is busy.
        let mut policy = IdleDrainPolicy::new(node06_config(), 4, 0).with_groups(&[0, 0, 1, 1]);
        let decision = policy.tick(310_000, &observations(&[6, 0, 0, 0]));
        assert_eq!(decision.upstreams[0].state, UpstreamDrainState::Warm);
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Warm);
        assert_eq!(decision.upstreams[3].state, UpstreamDrainState::Draining);
    }

    #[test]
    fn non_parkable_replicas_are_immediately_restored_and_never_reselected() {
        let mut policy = IdleDrainPolicy::new(node06_config(), 2, 0);
        let decision = policy.tick(310_000, &observations(&[1, 0]));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Draining);

        policy.set_parkable(1, false);
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Warm));

        let decision = policy.tick(900_000, &observations(&[1, 0]));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Warm);
        assert!(!decision.upstreams[1].fenced);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: u64 = 60_000;

    fn config(mode: IdleDrainMode) -> IdleDrainConfig {
        IdleDrainConfig {
            mode,
            idle_after: Duration::from_mins(10),
            min_warm: 1,
            cooldown: Duration::from_mins(5),
            drain_grace: Duration::from_secs(30),
            ..IdleDrainConfig::default()
        }
    }

    fn healthy_idle(count: usize) -> Vec<UpstreamObservation> {
        vec![
            UpstreamObservation {
                healthy: true,
                inflight: 0,
                awake: true,
            };
            count
        ]
    }

    /// Drives the policy to a settled drained state and returns the tick clock.
    fn drain_one(policy: &mut IdleDrainPolicy) -> u64 {
        let mut now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(2));
        now += MINUTE;
        policy.tick(now, &healthy_idle(2));
        now
    }

    #[test]
    fn a_waking_replica_is_not_counted_toward_parking_another() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 3, 0);
        let mut observed = healthy_idle(3);
        observed[0].awake = false;
        observed[1].awake = false;
        // Only replica 2 can serve; parking it would leave nothing routable.
        let decision = policy.tick(11 * MINUTE, &observed);
        assert_eq!(decision.desired_running(), 3);
    }

    #[test]
    fn restoring_the_floor_counts_a_waking_replica_and_does_not_cascade() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 3, 0);
        let mut now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(3));
        now += 6 * MINUTE;
        policy.tick(now, &healthy_idle(3));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Draining));
        assert_eq!(policy.state(2), Some(UpstreamDrainState::Drained));

        // The warm replica fails: the floor wakes exactly one parked replica.
        let mut observed = healthy_idle(3);
        observed[0].healthy = false;
        observed[1].awake = false;
        observed[2].awake = false;
        now += MINUTE;
        let decision = policy.tick(now, &observed);
        assert_eq!(decision.desired_running(), 2);
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Warm));

        // While replica 1 is still waking it is intended capacity; the floor
        // is met and replica 2 stays parked.
        now += MINUTE;
        let decision = policy.tick(now, &observed);
        assert_eq!(decision.desired_running(), 2);
        assert_eq!(policy.state(2), Some(UpstreamDrainState::Drained));
    }

    #[test]
    fn the_warm_floor_holds_per_model_group() {
        // Replicas 0-2 serve one model, replica 3 the only copy of another.
        let mut policy =
            IdleDrainPolicy::new(config(IdleDrainMode::Drain), 4, 0).with_groups(&[0, 0, 0, 1]);
        let mut now = 11 * MINUTE;
        for _ in 0..10 {
            let decision = policy.tick(now, &healthy_idle(4));
            assert!(
                decision.upstreams[3].desired_running,
                "the only replica of its model is never parked"
            );
            assert!(
                decision.upstreams[..3]
                    .iter()
                    .any(|intent| intent.desired_running)
            );
            now += 6 * MINUTE;
        }
        assert_eq!(policy.state(0), Some(UpstreamDrainState::Warm));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Drained));
        assert_eq!(policy.state(2), Some(UpstreamDrainState::Drained));
    }

    #[test]
    fn the_floor_is_restored_only_in_the_group_that_lost_capacity() {
        let mut policy =
            IdleDrainPolicy::new(config(IdleDrainMode::Drain), 4, 0).with_groups(&[0, 0, 1, 1]);
        let mut now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(4));
        now += 6 * MINUTE;
        policy.tick(now, &healthy_idle(4));
        assert_eq!(policy.state(3), Some(UpstreamDrainState::Drained));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Draining));

        let mut observed = healthy_idle(4);
        observed[0].healthy = false;
        now += MINUTE;
        policy.tick(now, &observed);
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Warm));
        assert_eq!(
            policy.state(3),
            Some(UpstreamDrainState::Drained),
            "group 1 still has its warm replica"
        );
    }

    #[test]
    fn off_mode_never_fences_or_publishes_intent() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Off), 2, 0);
        let decision = policy.tick(24 * 60 * MINUTE, &healthy_idle(2));
        assert!(!decision.idle);
        assert_eq!(decision.desired_running(), 2);
        assert!(decision.upstreams.iter().all(|intent| !intent.fenced));
        assert!(
            decision
                .upstreams
                .iter()
                .all(|intent| intent.state == UpstreamDrainState::Warm)
        );
    }

    #[test]
    fn stays_warm_until_the_idle_window_elapses() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        // One second short of the 10-minute threshold.
        let decision = policy.tick(10 * MINUTE - 1_000, &healthy_idle(2));
        assert!(!decision.idle);
        assert_eq!(decision.desired_running(), 2);
    }

    #[test]
    fn drains_exactly_one_replica_after_the_idle_window() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let decision = policy.tick(11 * MINUTE, &healthy_idle(2));
        assert!(decision.idle);
        assert_eq!(decision.desired_running(), 1);
        // Deterministically the highest index, so the same engine stays parked.
        assert_eq!(decision.upstreams[0].state, UpstreamDrainState::Warm);
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Draining);
        assert!(decision.upstreams[1].fenced);
        // Draining is not yet safe to stop: the grace period has not elapsed.
        assert!(!decision.upstreams[1].safe_to_stop);
    }

    #[test]
    fn never_drains_below_the_warm_floor() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let mut now = drain_one(&mut policy);
        // Keep ticking well past several cooldown windows.
        for _ in 0..20 {
            now += 10 * MINUTE;
            let decision = policy.tick(now, &healthy_idle(2));
            assert_eq!(
                decision.desired_running(),
                1,
                "warm floor must hold at one replica"
            );
            assert_eq!(decision.upstreams[0].state, UpstreamDrainState::Warm);
        }
    }

    #[test]
    fn single_upstream_fleet_never_drains() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 1, 0);
        let decision = policy.tick(24 * 60 * MINUTE, &healthy_idle(1));
        assert!(decision.idle);
        assert_eq!(decision.desired_running(), 1);
        assert_eq!(decision.upstreams[0].state, UpstreamDrainState::Warm);
    }

    #[test]
    fn higher_warm_floor_blocks_draining_a_two_engine_fleet() {
        let mut policy = IdleDrainPolicy::new(
            IdleDrainConfig {
                min_warm: 2,
                ..config(IdleDrainMode::Drain)
            },
            2,
            0,
        );
        let decision = policy.tick(24 * 60 * MINUTE, &healthy_idle(2));
        assert_eq!(decision.desired_running(), 2);
    }

    #[test]
    fn zero_warm_floor_is_clamped_to_one() {
        let mut policy = IdleDrainPolicy::new(
            IdleDrainConfig {
                min_warm: 0,
                ..config(IdleDrainMode::Drain)
            },
            2,
            0,
        );
        let mut now = drain_one(&mut policy);
        for _ in 0..10 {
            now += 10 * MINUTE;
            let decision = policy.tick(now, &healthy_idle(2));
            assert_eq!(
                decision.desired_running(),
                1,
                "must never park every engine"
            );
        }
    }

    #[test]
    fn unhealthy_replica_does_not_count_toward_the_warm_floor() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let observations = vec![
            UpstreamObservation {
                healthy: false,
                inflight: 0,
                awake: true,
            },
            UpstreamObservation {
                healthy: true,
                inflight: 0,
                awake: true,
            },
        ];
        // Only one replica is actually serving, so parking the other would
        // leave nothing warm.
        let decision = policy.tick(24 * 60 * MINUTE, &observations);
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Warm);
        assert!(decision.upstreams.iter().all(|intent| !intent.fenced));
    }

    #[test]
    fn promotes_to_drained_only_after_the_grace_period() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(2));
        // 20s later: inside the 30s grace window.
        let decision = policy.tick(now + 20_000, &healthy_idle(2));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Draining);
        assert!(!decision.upstreams[1].safe_to_stop);
        // 40s later: grace elapsed.
        let decision = policy.tick(now + 40_000, &healthy_idle(2));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Drained);
        assert!(decision.upstreams[1].safe_to_stop);
    }

    #[test]
    fn inflight_on_a_draining_replica_restarts_the_grace_period() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(2));
        let busy = vec![
            UpstreamObservation {
                healthy: true,
                inflight: 0,
                awake: true,
            },
            UpstreamObservation {
                healthy: true,
                inflight: 1,
                awake: true,
            },
        ];
        // A request still draining out resets the clock and un-idles the fleet.
        let decision = policy.tick(now + 25_000, &busy);
        assert!(!decision.idle);
        // Activity implied by inflight work resumes the replica outright.
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Warm);
    }

    #[test]
    fn activity_resumes_a_drained_replica_immediately() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let now = drain_one(&mut policy);
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Drained));

        policy.observe_activity(now + 1_000);
        let decision = policy.tick(now + 1_100, &healthy_idle(2));
        assert!(!decision.idle);
        assert_eq!(decision.desired_running(), 2);
        assert!(decision.upstreams.iter().all(|intent| !intent.fenced));
        assert_eq!(decision.transitions, vec![(1, UpstreamDrainState::Warm)]);
    }

    #[test]
    fn resume_bypasses_the_cooldown_that_gates_draining() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let now = drain_one(&mut policy);
        policy.observe_activity(now);
        // Resume lands immediately, far inside the 5-minute cooldown.
        let decision = policy.tick(now + 1, &healthy_idle(2));
        assert_eq!(decision.desired_running(), 2);
    }

    #[test]
    fn cooldown_gates_a_second_drain_after_a_resume() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 3, 0);
        let mut now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(3));
        assert_eq!(policy.state(2), Some(UpstreamDrainState::Draining));
        // Immediately eligible by warm floor, but the cooldown has not elapsed.
        now += MINUTE;
        let decision = policy.tick(now, &healthy_idle(3));
        assert_eq!(decision.desired_running(), 2);
        // Past the cooldown the second replica may park too.
        now += 5 * MINUTE;
        let decision = policy.tick(now, &healthy_idle(3));
        assert_eq!(decision.desired_running(), 1);
        assert_eq!(decision.upstreams[0].state, UpstreamDrainState::Warm);
    }

    #[test]
    fn observe_mode_advances_state_without_fencing_or_stop_intent() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Observe), 2, 0);
        let mut now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(2));
        now += MINUTE;
        let decision = policy.tick(now, &healthy_idle(2));
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Drained);
        // The state machine ran, but routing is untouched and nothing may be
        // stopped, because an unfenced replica can still receive traffic.
        assert!(decision.upstreams.iter().all(|intent| !intent.fenced));
        assert!(decision.upstreams.iter().all(|intent| !intent.safe_to_stop));
    }

    #[test]
    fn missing_observation_is_treated_as_unhealthy_and_busy() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let mut now = 11 * MINUTE;
        // Only one observation supplied for a two-replica fleet.
        let short = healthy_idle(1);
        let decision = policy.tick(now, &short);
        // The unobserved replica cannot be counted warm, so nothing is parked.
        assert_eq!(decision.desired_running(), 2);

        // It also cannot be promoted to drained once fenced.
        policy.tick(now, &healthy_idle(2));
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Draining));
        now += 10 * MINUTE;
        let decision = policy.tick(now, &short);
        assert_ne!(decision.upstreams[1].state, UpstreamDrainState::Drained);
        assert!(!decision.upstreams[1].safe_to_stop);
    }

    #[test]
    fn a_stopped_drained_replica_stays_parked_and_is_not_replaced() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let mut now = drain_one(&mut policy);
        // The privileged actor stopped it, so it now probes unhealthy.
        let stopped = vec![
            UpstreamObservation {
                healthy: true,
                inflight: 0,
                awake: true,
            },
            UpstreamObservation {
                healthy: false,
                inflight: 0,
                awake: true,
            },
        ];
        for _ in 0..10 {
            now += 10 * MINUTE;
            let decision = policy.tick(now, &stopped);
            assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Drained);
            assert_eq!(decision.upstreams[0].state, UpstreamDrainState::Warm);
            assert_eq!(decision.desired_running(), 1);
        }
    }

    #[test]
    fn transitions_are_reported_once_per_change() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let now = 11 * MINUTE;
        let decision = policy.tick(now, &healthy_idle(2));
        assert_eq!(
            decision.transitions,
            vec![(1, UpstreamDrainState::Draining)]
        );
        // A tick that changes nothing reports nothing.
        let decision = policy.tick(now + 1_000, &healthy_idle(2));
        assert!(decision.transitions.is_empty());
    }

    /// Regression for a defect the randomized sweep found: parking replica 1
    /// while both were healthy, then losing replica 0, left the fleet with
    /// nothing serving and a healthy replica sitting fenced. During an idle
    /// window no traffic would arrive to resume it, so the fleet would stay at
    /// zero capacity until a request finally hit an empty candidate set.
    #[test]
    fn losing_the_warm_replica_restores_a_parked_healthy_one() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let mut now = drain_one(&mut policy);
        assert_eq!(policy.state(1), Some(UpstreamDrainState::Drained));

        // The replica that stayed warm now fails, unrelated to the drain.
        now += MINUTE;
        let decision = policy.tick(
            now,
            &[
                UpstreamObservation {
                    healthy: false,
                    inflight: 0,
                    awake: true,
                },
                UpstreamObservation {
                    healthy: true,
                    inflight: 0,
                    awake: true,
                },
            ],
        );
        assert_eq!(
            decision.upstreams[1].state,
            UpstreamDrainState::Warm,
            "the parked healthy replica must be restored, not left fenced"
        );
        assert!(!decision.upstreams[1].fenced);
        assert!(decision.upstreams[1].desired_running);
        assert!(
            !decision.upstreams[1].safe_to_stop,
            "a restored replica must never still read as safe to stop"
        );
    }

    /// Restoring cannot invent capacity: if the parked replica is itself
    /// unhealthy, un-fencing it would only advertise a replica that still
    /// cannot serve, so it stays parked.
    #[test]
    fn an_unhealthy_parked_replica_is_not_restored() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let mut now = drain_one(&mut policy);
        now += MINUTE;
        let decision = policy.tick(
            now,
            &[
                UpstreamObservation {
                    healthy: false,
                    inflight: 0,
                    awake: true,
                },
                UpstreamObservation {
                    healthy: false,
                    inflight: 0,
                    awake: true,
                },
            ],
        );
        assert_eq!(decision.upstreams[1].state, UpstreamDrainState::Drained);
    }

    /// Deterministic LCG so the randomized sweep below is reproducible without
    /// pulling in a dependency.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    /// The safety property, swept over randomized traffic: whatever sequence of
    /// activity, health flips, and in-flight work occurs, the policy must never
    /// fence so many replicas that fewer than the warm floor remain serving.
    ///
    /// This is the invariant the whole design exists to protect, so it is
    /// checked against arbitrary input rather than only hand-picked sequences.
    #[test]
    fn warm_floor_holds_under_randomized_activity_and_ticks() {
        for seed in 0..64_u64 {
            for fleet in 2..=4_usize {
                let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9).wrapping_add(1));
                let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), fleet, 0);
                let mut now = 0_u64;
                for _ in 0..200 {
                    now += rng.below(20 * MINUTE) + 1;
                    let observations = (0..fleet)
                        .map(|_| UpstreamObservation {
                            // Health flips freely, including all-unhealthy.
                            healthy: rng.below(4) != 0,
                            inflight: usize::try_from(rng.below(3)).unwrap_or(0),
                            awake: true,
                        })
                        .collect::<Vec<_>>();
                    if rng.below(3) == 0 {
                        policy.observe_activity(now);
                    }
                    let decision = policy.tick(now, &observations);

                    let serving = decision
                        .upstreams
                        .iter()
                        .zip(observations.iter())
                        .filter(|(intent, observation)| !intent.fenced && observation.healthy)
                        .count();
                    let fenced_healthy = decision
                        .upstreams
                        .iter()
                        .zip(observations.iter())
                        .filter(|(intent, observation)| intent.fenced && observation.healthy)
                        .count();
                    // The policy may only park a healthy replica while at least
                    // `min_warm` healthy replicas remain unfenced. When every
                    // replica is unhealthy there is nothing to protect and
                    // nothing was parked by this policy either.
                    assert!(
                        fenced_healthy == 0 || serving >= policy.config().effective_min_warm(),
                        "seed {seed} fleet {fleet}: parked {fenced_healthy} healthy replicas \
                         leaving only {serving} serving"
                    );
                }
            }
        }
    }

    /// Activity timestamps can arrive out of order when concurrent requests
    /// stamp the clock; the newest must win so a late straggler cannot make an
    /// active fleet look idle.
    #[test]
    fn out_of_order_activity_keeps_the_latest_timestamp() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        policy.observe_activity(20 * MINUTE);
        // A stale stamp from a slower thread must not rewind the clock.
        policy.observe_activity(MINUTE);
        let decision = policy.tick(25 * MINUTE, &healthy_idle(2));
        assert!(
            !decision.idle,
            "only 5 minutes have passed since the newest activity"
        );
        assert_eq!(decision.desired_running(), 2);
    }

    /// A replica that is stopped and later restarted must not be readmitted by
    /// health alone; only traffic clears the fence.
    #[test]
    fn a_restarted_replica_stays_parked_until_traffic_arrives() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 2, 0);
        let mut now = drain_one(&mut policy);
        // Stopped, then healthy again after its restart completes.
        now += 10 * MINUTE;
        policy.tick(
            now,
            &[
                UpstreamObservation {
                    healthy: true,
                    inflight: 0,
                    awake: true,
                },
                UpstreamObservation {
                    healthy: false,
                    inflight: 0,
                    awake: true,
                },
            ],
        );
        now += 10 * MINUTE;
        let decision = policy.tick(now, &healthy_idle(2));
        assert_eq!(
            decision.upstreams[1].state,
            UpstreamDrainState::Drained,
            "recovered health alone must not resume a parked replica"
        );
        policy.observe_activity(now);
        let decision = policy.tick(now + 1, &healthy_idle(2));
        assert_eq!(decision.desired_running(), 2);
    }

    /// Every fenced replica resumes together, not one per tick, so returning
    /// traffic recovers the whole fleet at once.
    #[test]
    fn resume_clears_every_fenced_replica_in_one_tick() {
        let mut policy = IdleDrainPolicy::new(config(IdleDrainMode::Drain), 3, 0);
        let mut now = 11 * MINUTE;
        policy.tick(now, &healthy_idle(3));
        now += 6 * MINUTE;
        let decision = policy.tick(now, &healthy_idle(3));
        assert_eq!(decision.desired_running(), 1, "two replicas parked");

        policy.observe_activity(now);
        let decision = policy.tick(now + 1, &healthy_idle(3));
        assert_eq!(decision.desired_running(), 3);
        assert!(decision.upstreams.iter().all(|intent| !intent.fenced));
        assert_eq!(decision.transitions.len(), 2, "both resumed in one tick");
    }

    #[test]
    fn state_labels_and_codes_are_stable() {
        assert_eq!(UpstreamDrainState::Warm.label(), "warm");
        assert_eq!(UpstreamDrainState::Draining.label(), "draining");
        assert_eq!(UpstreamDrainState::Drained.label(), "drained");
        assert!((UpstreamDrainState::Warm.code() - 0.0).abs() < f64::EPSILON);
        assert!((UpstreamDrainState::Drained.code() - 2.0).abs() < f64::EPSILON);
        assert_eq!(IdleDrainMode::Off.label(), "off");
        assert_eq!(IdleDrainMode::Observe.label(), "observe");
        assert_eq!(IdleDrainMode::Drain.label(), "drain");
    }
}
