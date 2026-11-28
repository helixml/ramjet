//! Engine parking actuation for the idle-drain policy.
//!
//! [`crate::idle_drain`] decides *whether* a replica should be parked. This
//! module decides *how*, and is the first actuator the load balancer is
//! allowed to carry out itself.
//!
//! That split originally existed because converging containers needs a Docker
//! socket, which is root-equivalent on the host, and the balancer sits in the
//! production request path. vLLM's sleep mode removes the objection rather
//! than working around it: parking becomes `POST /sleep` and resuming becomes
//! `POST /wake_up`, authenticated with the same upstream bearer token the
//! balancer already holds for its readiness probes. The authority gained is
//! reversible, engine-scoped, and strictly smaller than the routing authority
//! the balancer already exercises every request.
//!
//! Two invariants matter more than the state machine:
//!
//! * A parked or waking replica stays fenced from routing regardless of what
//!   the policy currently intends. Unfencing a replica whose weights are still
//!   in host memory would dispatch real traffic into a sleeping engine, and
//!   the policy's own resume path is deliberately immediate — it cannot wait
//!   for a device copy that has not happened yet.
//!
//!   A sleeping engine does not refuse work, it *hangs*: a request issued to a
//!   measured sleeping replica produced no response within ten seconds rather
//!   than an error. Routing into one stalls requests until their own timeouts
//!   instead of failing them fast, which is why this fence is an invariant and
//!   not an optimisation.
//! * Level-1 sleep offloads weights to host RAM, so parking is bounded by a
//!   concurrency cap as well as by the warm floor. The warm floor cannot
//!   express that, because it counts replicas rather than bytes.
//!
//!   The cost is worse than "one replica's weights while it is parked". A
//!   2026-08-20 measurement on node06 recorded a Qwen3.8-27B TP2 engine taking
//!   about 38GiB of host memory on its first sleep and **not returning it on
//!   wake**: available memory stayed at 4.5GiB with the engine awake and
//!   serving, and only stopping the container recovered it. Treat the cap as
//!   bounding how many replicas may *ever* park during a container's lifetime,
//!   not how many are parked right now.
//!
//! Actuation never reports failure into `/health` or upstream health. A
//! replica whose sleep or wake call failed is fenced and reconciled, not
//! marked down: the engine is still serving, and a balancer that cannot park
//! an idle replica has lost an optimisation, not a capability.

use crate::idle_drain::UpstreamIntent;

/// How the balancer converges a replica onto the policy's intent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParkActuator {
    /// Publish intent only and leave convergence to an external actor. This is
    /// the historic behaviour, retained for deployments whose parking is
    /// container stop/start rather than engine sleep.
    Off,
    /// Park with vLLM sleep mode over the engine's own authenticated HTTP API.
    #[default]
    Sleep,
}

impl ParkActuator {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Sleep => "sleep",
        }
    }

    /// Whether this balancer issues sleep and wake calls itself.
    #[must_use]
    pub const fn actuates(self) -> bool {
        matches!(self, Self::Sleep)
    }
}

/// vLLM sleep depth, as accepted by `POST /sleep?level=`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SleepLevel {
    /// Offload weights to host memory and discard the KV cache. Waking is a
    /// host-to-device copy, so it is fast but the offloaded weights occupy
    /// host RAM for the whole parked window.
    #[default]
    Offload,
    /// Discard weights as well as the KV cache. Costs no host RAM while
    /// parked, but waking re-reads the model, which a small page cache or a
    /// capped ZFS ARC will not absorb.
    Discard,
}

impl SleepLevel {
    #[must_use]
    pub const fn wire(self) -> u8 {
        match self {
            Self::Offload => 1,
            Self::Discard => 2,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Offload => "offload",
            Self::Discard => "discard",
        }
    }
}

/// Tuning for the actuator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EngineParkConfig {
    pub actuator: ParkActuator,
    pub level: SleepLevel,
    /// Replicas that may be parked at once. Bounds host-memory consumption of
    /// level-1 offload independently of the warm floor.
    pub max_parked: usize,
}

impl Default for EngineParkConfig {
    fn default() -> Self {
        Self {
            actuator: ParkActuator::Sleep,
            level: SleepLevel::Offload,
            max_parked: 1,
        }
    }
}

/// What this balancer believes about a replica's parked state.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParkState {
    /// Weights are resident and the replica may serve.
    #[default]
    Awake,
    /// A sleep call is in flight.
    Parking,
    /// The engine acknowledged sleep.
    Parked,
    /// A wake call is in flight.
    Waking,
    /// The last actuation failed, so the real state is not known. Treated as
    /// unroutable until a reconciliation observes `/is_sleeping`.
    Unknown,
}

impl ParkState {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Awake => "awake",
            Self::Parking => "parking",
            Self::Parked => "parked",
            Self::Waking => "waking",
            Self::Unknown => "unknown",
        }
    }

    /// Stable numeric encoding for the exported gauge.
    #[must_use]
    pub const fn code(self) -> f64 {
        match self {
            Self::Awake => 0.0,
            Self::Parking => 1.0,
            Self::Parked => 2.0,
            Self::Waking => 3.0,
            Self::Unknown => 4.0,
        }
    }

    /// Whether routing must withhold this replica irrespective of policy
    /// intent.
    ///
    /// `Parking` is included because the sleep call may already have taken
    /// effect on the engine by the time the balancer sees an error or a
    /// timeout; `Unknown` because a failed call proves nothing either way.
    #[must_use]
    pub const fn must_fence(self) -> bool {
        matches!(
            self,
            Self::Parking | Self::Parked | Self::Waking | Self::Unknown
        )
    }

    /// Whether the replica may be holding host memory for offloaded weights.
    ///
    /// Only `Awake` releases the slot. `Waking` still holds the weights in
    /// host memory until its device copy completes, and `Unknown` may still be
    /// asleep; counting either as free would let another replica park past
    /// the cap.
    #[must_use]
    pub const fn occupies_park_slot(self) -> bool {
        !matches!(self, Self::Awake)
    }
}

/// One actuation the balancer should perform this round.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParkAction {
    /// `POST /sleep?level=&mode=abort`.
    Sleep,
    /// `POST /wake_up`.
    Wake,
    /// `GET /is_sleeping`, to recover from an unknown state.
    Reconcile,
}

impl ParkAction {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sleep => "sleep",
            Self::Wake => "wake",
            Self::Reconcile => "reconcile",
        }
    }
}

/// Whether routing must withhold a replica, combining the policy's intent with
/// what this balancer believes about the engine's sleep state.
///
/// This is the single authority expression, and it exists as a function so
/// that every path applying routing authority uses the same rule rather than
/// re-deriving it. Two callers apply it per round — once when the policy's
/// intent is published, and again after actuation moves the sleep state — and
/// a simulation exercises the same function rather than a copy of it.
///
/// The park state can only ever *add* a fence. The policy unfences a replica
/// the instant it wants it running, which is right for its purpose and wrong
/// for dispatch: the weights may still be in host memory.
#[must_use]
pub fn fenced(intent: UpstreamIntent, park: ParkState) -> bool {
    intent.fenced || park.must_fence()
}

/// Chooses this round's actuations from the policy's intent and the balancer's
/// current belief about each replica.
///
/// Resuming is evaluated before parking and is never rate-limited or capped,
/// mirroring the asymmetry in the policy itself: being short of capacity costs
/// a wake latency on real traffic, while parking late costs watt-minutes.
///
/// Returns one optional action per upstream, in upstream order, so the caller
/// can dispatch them without re-deriving indices.
#[must_use]
pub fn plan(
    intents: &[UpstreamIntent],
    states: &[ParkState],
    config: &EngineParkConfig,
) -> Vec<Option<ParkAction>> {
    plan_with_slots(intents, states, &[], &[], config)
}

/// Like [`plan`], additionally accounting for:
///
/// * `allocated_slots`: replicas that have already offloaded weights to host
///   RAM at least once in their container lifetime. vLLM level-1 sleep retains
///   that host memory after wake, so `config.max_parked` bounds the number of
///   distinct replicas that may *ever* allocate a slot: re-parking a replica
///   with `allocated_slots[u] == true` is free, whereas parking a brand-new
///   replica requires `allocated_count < config.max_parked`.
/// * `sleep_unsupported`: replicas whose engine returned `404`/`405`/`501` for
///   sleep endpoints; neither `Sleep` nor `Reconcile` is planned for them.
#[must_use]
pub fn plan_with_slots(
    intents: &[UpstreamIntent],
    states: &[ParkState],
    allocated_slots: &[bool],
    sleep_unsupported: &[bool],
    config: &EngineParkConfig,
) -> Vec<Option<ParkAction>> {
    let mut actions = vec![None; intents.len()];
    if !config.actuator.actuates() {
        return actions;
    }

    // Resume first. A replica the policy wants running must leave the parked
    // set before anything else is allowed to enter it, so a fleet flipping
    // from idle to busy never transiently exceeds the cap.
    for (upstream, intent) in intents.iter().enumerate() {
        let Some(state) = states.get(upstream).copied() else {
            continue;
        };
        let unsupported = sleep_unsupported.get(upstream).copied().unwrap_or(false);
        // An unknown replica is reconciled whatever the intent: it holds a
        // park slot until its real state is observed, so leaving it unknown
        // while the policy wants it parked would leak that slot forever.
        actions[upstream] = match state {
            ParkState::Unknown if !unsupported => Some(ParkAction::Reconcile),
            ParkState::Parked | ParkState::Parking if intent.desired_running => {
                Some(ParkAction::Wake)
            }
            _ => None,
        };
    }

    // Park only what remains within the lifetime cap: count every replica that
    // currently occupies a slot OR has previously allocated one in this
    // container's lifetime.
    let mut occupied = (0..states.len().max(allocated_slots.len()))
        .filter(|&upstream| {
            states
                .get(upstream)
                .is_some_and(|state| state.occupies_park_slot())
                || allocated_slots.get(upstream).copied().unwrap_or(false)
        })
        .count();
    for (upstream, intent) in intents.iter().enumerate() {
        if actions[upstream].is_some() {
            continue;
        }
        let Some(state) = states.get(upstream).copied() else {
            continue;
        };
        if sleep_unsupported.get(upstream).copied().unwrap_or(false) {
            continue;
        }
        if intent.desired_running || !intent.safe_to_stop || state != ParkState::Awake {
            continue;
        }
        if config.max_parked == 0 {
            continue;
        }
        let already_allocated = allocated_slots.get(upstream).copied().unwrap_or(false);
        if !already_allocated && occupied >= config.max_parked {
            continue;
        }
        actions[upstream] = Some(ParkAction::Sleep);
        if !already_allocated {
            occupied += 1;
        }
    }

    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intent(desired_running: bool, safe_to_stop: bool) -> UpstreamIntent {
        UpstreamIntent {
            state: crate::idle_drain::UpstreamDrainState::Warm,
            fenced: !desired_running,
            desired_running,
            safe_to_stop,
        }
    }

    fn config(max_parked: usize) -> EngineParkConfig {
        EngineParkConfig {
            actuator: ParkActuator::Sleep,
            level: SleepLevel::Offload,
            max_parked,
        }
    }

    #[test]
    fn actuator_off_plans_nothing_even_when_the_policy_wants_a_park() {
        let intents = [intent(true, false), intent(false, true)];
        let states = [ParkState::Awake, ParkState::Awake];
        let plan = plan(
            &intents,
            &states,
            &EngineParkConfig {
                actuator: ParkActuator::Off,
                ..config(1)
            },
        );
        assert_eq!(plan, vec![None, None]);
    }

    #[test]
    fn a_replica_the_policy_released_is_slept_once_it_is_safe_to_stop() {
        let intents = [intent(true, false), intent(false, true)];
        let states = [ParkState::Awake, ParkState::Awake];
        assert_eq!(
            plan(&intents, &states, &config(1)),
            vec![None, Some(ParkAction::Sleep)]
        );
    }

    #[test]
    fn a_fenced_replica_is_not_slept_until_its_drain_grace_has_elapsed() {
        // `safe_to_stop` is the policy's statement that inflight work has
        // finished; sleeping before it would abort live requests.
        let intents = [intent(true, false), intent(false, false)];
        let states = [ParkState::Awake, ParkState::Awake];
        assert_eq!(plan(&intents, &states, &config(1)), vec![None, None]);
    }

    #[test]
    fn the_concurrency_cap_bounds_host_memory_independently_of_the_warm_floor() {
        // Three releasable replicas, but level-1 offload only has room for one.
        let intents = [
            intent(false, true),
            intent(false, true),
            intent(false, true),
        ];
        let states = [ParkState::Awake; 3];
        assert_eq!(
            plan(&intents, &states, &config(1)),
            vec![Some(ParkAction::Sleep), None, None]
        );
    }

    #[test]
    fn an_already_parked_replica_occupies_its_slot() {
        let intents = [intent(false, true), intent(false, true)];
        let states = [ParkState::Parked, ParkState::Awake];
        assert_eq!(plan(&intents, &states, &config(1)), vec![None, None]);
    }

    #[test]
    fn an_in_flight_sleep_occupies_its_slot_so_rounds_cannot_oversubscribe() {
        let intents = [intent(false, true), intent(false, true)];
        let states = [ParkState::Parking, ParkState::Awake];
        assert_eq!(plan(&intents, &states, &config(1)), vec![None, None]);
    }

    #[test]
    fn resuming_is_immediate_and_ignores_the_cap() {
        let intents = [intent(true, false), intent(true, false)];
        let states = [ParkState::Parked, ParkState::Parked];
        assert_eq!(
            plan(&intents, &states, &config(1)),
            vec![Some(ParkAction::Wake), Some(ParkAction::Wake)]
        );
    }

    #[test]
    fn a_wake_frees_its_slot_before_another_replica_may_park_in_the_same_round() {
        // Replica 0 is being resumed while replica 1 becomes releasable. The
        // cap is one, and 0 still holds the slot, so 1 must wait a round
        // rather than briefly doubling offloaded weights in host memory.
        let intents = [intent(true, false), intent(false, true)];
        let states = [ParkState::Parked, ParkState::Awake];
        assert_eq!(
            plan(&intents, &states, &config(1)),
            vec![Some(ParkAction::Wake), None]
        );
    }

    #[test]
    fn a_failed_actuation_is_reconciled_rather_than_assumed_awake() {
        let intents = [intent(true, false)];
        let states = [ParkState::Unknown];
        assert_eq!(
            plan(&intents, &states, &config(1)),
            vec![Some(ParkAction::Reconcile)]
        );
    }

    #[test]
    fn an_unknown_replica_is_never_slept_because_it_may_already_be_asleep() {
        // It is reconciled instead, so its park slot is not leaked while the
        // policy keeps wanting it parked.
        let intents = [intent(false, true)];
        let states = [ParkState::Unknown];
        assert_eq!(
            plan(&intents, &states, &config(1)),
            vec![Some(ParkAction::Reconcile)]
        );
    }

    #[test]
    fn waking_and_unknown_replicas_occupy_park_slots() {
        // A waking replica's weights stay in host memory until its device
        // copy completes, and an unknown one may still be asleep; another
        // replica must not park past the cap meanwhile.
        for occupied in [ParkState::Waking, ParkState::Unknown] {
            assert!(occupied.occupies_park_slot(), "{}", occupied.label());
            let intents = [intent(true, false), intent(false, true)];
            let states = [occupied, ParkState::Awake];
            let planned = plan(&intents, &states, &config(1));
            assert_eq!(planned[1], None, "{} must hold the slot", occupied.label());
        }
        assert!(!ParkState::Awake.occupies_park_slot());
    }

    #[test]
    fn a_wake_already_in_flight_is_not_reissued() {
        let intents = [intent(true, false)];
        let states = [ParkState::Waking];
        assert_eq!(plan(&intents, &states, &config(1)), vec![None]);
    }

    #[test]
    fn every_state_that_may_be_mid_transition_fences_routing() {
        assert!(!ParkState::Awake.must_fence());
        for state in [
            ParkState::Parking,
            ParkState::Parked,
            ParkState::Waking,
            ParkState::Unknown,
        ] {
            assert!(state.must_fence(), "{} must fence", state.label());
        }
    }

    #[test]
    fn state_codes_and_labels_are_unique() {
        let states = [
            ParkState::Awake,
            ParkState::Parking,
            ParkState::Parked,
            ParkState::Waking,
            ParkState::Unknown,
        ];
        let mut codes = states.iter().map(|state| state.code()).collect::<Vec<_>>();
        codes.sort_by(f64::total_cmp);
        codes.dedup();
        assert_eq!(codes.len(), states.len());
        let mut labels = states.iter().map(|state| state.label()).collect::<Vec<_>>();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), states.len());
    }

    #[test]
    fn sleep_levels_map_to_the_documented_vllm_wire_values() {
        assert_eq!(SleepLevel::Offload.wire(), 1);
        assert_eq!(SleepLevel::Discard.wire(), 2);
    }

    #[test]
    fn lifetime_cap_blocks_parking_a_new_replica_after_another_woke_but_reparking_same_is_free() {
        // Replica 0 previously slept and woke (allocated_slots[0] == true).
        // With max_parked == 1, replica 1 must NOT allocate a second host-RAM
        // slot even though replica 0 is currently Awake.
        let intents = [intent(true, false), intent(false, true)];
        let states = [ParkState::Awake, ParkState::Awake];
        let allocated = [true, false];
        assert_eq!(
            plan_with_slots(&intents, &states, &allocated, &[], &config(1)),
            vec![None, None]
        );

        // Re-parking replica 0 itself is free because its host-RAM slot is
        // already accounted for.
        let intents_repark = [intent(false, true), intent(false, true)];
        assert_eq!(
            plan_with_slots(&intents_repark, &states, &allocated, &[], &config(1)),
            vec![Some(ParkAction::Sleep), None]
        );

        // max_parked == 0 disables parking even for previously allocated slots.
        assert_eq!(
            plan_with_slots(&intents_repark, &states, &allocated, &[], &config(0)),
            vec![None, None]
        );
    }

    #[test]
    fn sleep_unsupported_skips_sleep_and_reconcile() {
        let intents = [intent(false, true), intent(false, true)];
        let states = [ParkState::Awake, ParkState::Unknown];
        let unsupported = [true, true];
        assert_eq!(
            plan_with_slots(&intents, &states, &[], &unsupported, &config(2)),
            vec![None, None]
        );
    }
}
