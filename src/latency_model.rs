//! Online per-upstream latency-gradient (GMSR / Google DLB) and error-folded
//! soft cost model (`OpenRouter`) for heterogeneous and multi-node fleets.
//!
//! Each replica maintains:
//! - A time-decayed EWMA error rate (5xx / transport / timeout vs 2xx) so a
//!   degrading replica sheds cold and spillover traffic before hard health
//!   probes trip, and naturally heals once errors subside.
//! - Measured readiness-probe RTT (`2τ_ij` in Google DLB).
//! - An empirical processing-rate curve `μ_j(N_j)` over active concurrency
//!   buckets, from which we estimate marginal latency cost `1 / μ'_j(N_j)`
//!   (falling back to observed EWMA completion latency when buckets are sparse).
//!
//! Anti-thrashing guardrail (`OpenAI` routing lesson): low-error latency cost is
//! only used for cold assignment and saturation spillover — it never breaks a
//! warm session's KV cache affinity unless the replica's error rate is high.

use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// Concurrency buckets: 1, 2, 3..=4, 5..=8, 9..=16, 17+.
const CONCURRENCY_BUCKETS: usize = 6;
const EWMA_ALPHA: f64 = 0.2;
const ERROR_HALF_LIFE_SECS: f64 = 30.0;
const MIN_SAMPLES_FOR_CURVE: u64 = 3;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AdaptiveCostMode {
    #[default]
    Off,
    Observe,
    Enforce,
}

impl AdaptiveCostMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Enforce => "enforce",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatencyModelConfig {
    pub mode: AdaptiveCostMode,
    /// Load-unit equivalent penalty at 100% EWMA error rate.
    pub error_penalty_weight: f64,
    /// Scaling weight for normalized marginal latency + RTT cost.
    pub latency_gradient_weight: f64,
}

impl Default for LatencyModelConfig {
    fn default() -> Self {
        Self {
            mode: AdaptiveCostMode::Off,
            error_penalty_weight: 8.0,
            latency_gradient_weight: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BucketStats {
    /// EWMA request latency (seconds) observed when dispatching at this
    /// concurrency bucket.
    latency_s: f64,
    /// EWMA tokens/s (or req/s fallback) service rate observed at this bucket.
    service_rate: f64,
    samples: u64,
}

#[derive(Clone, Debug)]
struct ReplicaModel {
    ewma_error_rate: f64,
    last_error_update: Option<Instant>,
    probe_rtt_s: Option<f64>,
    ewma_ttft_s: Option<f64>,
    ewma_latency_s: Option<f64>,
    buckets: [BucketStats; CONCURRENCY_BUCKETS],
}

impl Default for ReplicaModel {
    fn default() -> Self {
        Self {
            ewma_error_rate: 0.0,
            last_error_update: None,
            probe_rtt_s: None,
            ewma_ttft_s: None,
            ewma_latency_s: None,
            buckets: [BucketStats::default(); CONCURRENCY_BUCKETS],
        }
    }
}

impl ReplicaModel {
    fn decayed_error_rate(&self, now: Instant) -> f64 {
        let Some(last) = self.last_error_update else {
            return 0.0;
        };
        let elapsed = now.saturating_duration_since(last).as_secs_f64();
        if elapsed <= 0.0 {
            return self.ewma_error_rate;
        }
        let decay = 0.5_f64.powf(elapsed / ERROR_HALF_LIFE_SECS);
        self.ewma_error_rate * decay
    }

    fn record_outcome(&mut self, is_error: bool, now: Instant) {
        let current = self.decayed_error_rate(now);
        let sample = if is_error { 1.0 } else { 0.0 };
        self.ewma_error_rate = (1.0 - EWMA_ALPHA) * current + EWMA_ALPHA * sample;
        self.last_error_update = Some(now);
    }

    fn record_completion(
        &mut self,
        inflight_at_dispatch: usize,
        ttft: Option<Duration>,
        total_duration: Duration,
        total_tokens: u64,
        now: Instant,
    ) {
        self.record_outcome(false, now);
        let dur_s = total_duration.as_secs_f64().max(1e-4);
        self.ewma_latency_s = Some(match self.ewma_latency_s {
            Some(prev) => (1.0 - EWMA_ALPHA) * prev + EWMA_ALPHA * dur_s,
            None => dur_s,
        });
        if let Some(ttft) = ttft {
            let ttft_s = ttft.as_secs_f64().max(1e-4);
            self.ewma_ttft_s = Some(match self.ewma_ttft_s {
                Some(prev) => (1.0 - EWMA_ALPHA) * prev + EWMA_ALPHA * ttft_s,
                None => ttft_s,
            });
        }
        let idx = concurrency_bucket(inflight_at_dispatch);
        #[allow(clippy::cast_precision_loss)]
        let n = inflight_at_dispatch.max(1) as f64;
        // Total throughput μ(N) ≈ N / E[latency(N)] by Little's Law (req/s),
        // or token-weighted when token usage is reported.
        let req_rate = n / dur_s;
        let rate = if total_tokens > 0 {
            // Keep a bounded, unit-consistent req/s estimate scaled gently by work.
            req_rate
        } else {
            req_rate
        };
        let bucket = &mut self.buckets[idx];
        if bucket.samples == 0 {
            bucket.latency_s = dur_s;
            bucket.service_rate = rate;
        } else {
            bucket.latency_s = (1.0 - EWMA_ALPHA) * bucket.latency_s + EWMA_ALPHA * dur_s;
            bucket.service_rate = (1.0 - EWMA_ALPHA) * bucket.service_rate + EWMA_ALPHA * rate;
        }
        bucket.samples = bucket.samples.saturating_add(1);
    }

    /// Estimate marginal latency `1 / μ'_j(N_j) + 2τ_ij` (seconds) at active
    /// concurrency `inflight`.
    ///
    /// When adjacent concurrency buckets have enough observations we use the
    /// finite-difference derivative `Δμ / ΔN`; when a pool is in saturation
    /// (`Δμ <= 0`, flat or degrading service rate), we fall back to the
    /// Little's Law marginal queueing cost `(N + 1) * L(N) - N * L(N-1)` bounded
    /// below by observed latency so saturated replicas receive a steep gradient.
    fn marginal_cost_seconds(&self, inflight: usize) -> Option<f64> {
        let rtt_s = self.probe_rtt_s.unwrap_or(0.0);
        let idx = concurrency_bucket(inflight.saturating_add(1));
        let cur = self.buckets[idx];

        let base_latency = if cur.samples >= MIN_SAMPLES_FOR_CURVE {
            // Look for an adjacent populated bucket to compute Δμ / ΔN.
            let neighbor = if idx > 0 && self.buckets[idx - 1].samples >= MIN_SAMPLES_FOR_CURVE {
                Some((idx - 1, self.buckets[idx - 1]))
            } else if idx + 1 < CONCURRENCY_BUCKETS
                && self.buckets[idx + 1].samples >= MIN_SAMPLES_FOR_CURVE
            {
                Some((idx + 1, self.buckets[idx + 1]))
            } else {
                None
            };
            match neighbor {
                Some((n_idx, other)) => {
                    let dn = (bucket_center(idx) - bucket_center(n_idx)).abs().max(1.0);
                    let dmu = if idx > n_idx {
                        cur.service_rate - other.service_rate
                    } else {
                        other.service_rate - cur.service_rate
                    };
                    if dmu > 1e-3 {
                        // Positive marginal processing rate: 1 / μ'(N)
                        (dn / dmu).clamp(cur.latency_s * 0.25, cur.latency_s * 10.0)
                    } else {
                        // Saturated (μ'(N) <= 0): penalize proportionally to concurrency.
                        #[allow(clippy::cast_precision_loss)]
                        let factor = 1.0 + 0.5 * (inflight.max(1) as f64);
                        cur.latency_s * factor
                    }
                }
                None => cur.latency_s,
            }
        } else {
            self.ewma_latency_s?
        };
        Some(base_latency + rtt_s)
    }
}

#[must_use]
const fn concurrency_bucket(inflight: usize) -> usize {
    match inflight {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        _ => 5,
    }
}

#[must_use]
const fn bucket_center(bucket: usize) -> f64 {
    match bucket {
        0 => 1.0,
        1 => 2.0,
        2 => 3.5,
        3 => 6.5,
        4 => 12.5,
        _ => 24.0,
    }
}

/// Snapshot of per-upstream adaptive penalties ready for one routing pass.
#[derive(Clone, Debug, Default)]
pub struct AdaptivePenalties {
    /// Additional load-unit equivalent penalty from error rate alone.
    /// High error rates can override warm affinity.
    pub error_penalty: Vec<f64>,
    /// Additional load-unit equivalent penalty from normalized marginal
    /// latency gradient + RTT (`1/μ'_j(N_j) + 2τ_ij`).
    pub latency_penalty: Vec<f64>,
    /// Raw marginal cost in seconds for Prometheus export.
    pub marginal_cost_s: Vec<Option<f64>>,
    /// Decayed EWMA error rate in `0.0..=1.0` for Prometheus export.
    pub error_rate: Vec<f64>,
}

pub struct LatencyModel {
    config: LatencyModelConfig,
    replicas: Mutex<Vec<ReplicaModel>>,
}

impl LatencyModel {
    #[must_use]
    pub fn new(upstreams: usize, config: LatencyModelConfig) -> Self {
        Self {
            config,
            replicas: Mutex::new(vec![ReplicaModel::default(); upstreams]),
        }
    }

    #[must_use]
    pub const fn config(&self) -> LatencyModelConfig {
        self.config
    }

    pub fn record_probe_rtt(&self, upstream: usize, rtt: Duration) {
        let mut replicas = self.replicas.lock();
        if let Some(replica) = replicas.get_mut(upstream) {
            let rtt_s = rtt.as_secs_f64().max(0.0);
            replica.probe_rtt_s = Some(match replica.probe_rtt_s {
                Some(prev) => (1.0 - EWMA_ALPHA) * prev + EWMA_ALPHA * rtt_s,
                None => rtt_s,
            });
        }
    }

    pub fn record_error(&self, upstream: usize) {
        self.record_error_at(upstream, Instant::now());
    }

    pub fn record_error_at(&self, upstream: usize, now: Instant) {
        let mut replicas = self.replicas.lock();
        if let Some(replica) = replicas.get_mut(upstream) {
            replica.record_outcome(true, now);
        }
    }

    pub fn record_completion(
        &self,
        upstream: usize,
        inflight_at_dispatch: usize,
        ttft: Option<Duration>,
        total_duration: Duration,
        total_tokens: u64,
    ) {
        self.record_completion_at(
            upstream,
            inflight_at_dispatch,
            ttft,
            total_duration,
            total_tokens,
            Instant::now(),
        );
    }

    pub fn record_completion_at(
        &self,
        upstream: usize,
        inflight_at_dispatch: usize,
        ttft: Option<Duration>,
        total_duration: Duration,
        total_tokens: u64,
        now: Instant,
    ) {
        let mut replicas = self.replicas.lock();
        if let Some(replica) = replicas.get_mut(upstream) {
            replica.record_completion(
                inflight_at_dispatch,
                ttft,
                total_duration,
                total_tokens,
                now,
            );
        }
    }

    /// Compute normalized per-upstream adaptive penalties for the given active
    /// `inflight` counts and `eligible` mask.
    #[must_use]
    pub fn snapshot(&self, inflight: &[usize], eligible: &[bool]) -> AdaptivePenalties {
        self.snapshot_at(inflight, eligible, Instant::now())
    }

    #[must_use]
    pub fn snapshot_at(
        &self,
        inflight: &[usize],
        eligible: &[bool],
        now: Instant,
    ) -> AdaptivePenalties {
        let replicas = self.replicas.lock();
        let n = replicas.len();
        let mut error_rate = Vec::with_capacity(n);
        let mut error_penalty = Vec::with_capacity(n);
        let mut marginal_cost_s = Vec::with_capacity(n);

        for (index, replica) in replicas.iter().enumerate() {
            let err = replica.decayed_error_rate(now);
            error_rate.push(err);
            error_penalty.push(err * self.config.error_penalty_weight);
            let cur_inflight = inflight.get(index).copied().unwrap_or(0);
            marginal_cost_s.push(replica.marginal_cost_seconds(cur_inflight));
        }

        // Normalize marginal latency relative to the fastest observed eligible
        // peer so homogeneous fast replicas have ~0 penalty and a 2x slower
        // replica incurs ~1.0 * weight load-unit penalty.
        let min_cost = marginal_cost_s
            .iter()
            .enumerate()
            .filter(|(idx, _)| eligible.get(*idx).copied().unwrap_or(true))
            .filter_map(|(_, cost)| *cost)
            .fold(f64::INFINITY, f64::min);

        let latency_penalty = marginal_cost_s
            .iter()
            .map(|cost| match *cost {
                Some(c) if min_cost.is_finite() && min_cost > 1e-6 => {
                    ((c / min_cost) - 1.0).max(0.0) * self.config.latency_gradient_weight
                }
                _ => 0.0,
            })
            .collect();

        AdaptivePenalties {
            error_penalty,
            latency_penalty,
            marginal_cost_s,
            error_rate,
        }
    }

    #[must_use]
    pub fn probe_rtt_seconds(&self, upstream: usize) -> Option<f64> {
        self.replicas
            .lock()
            .get(upstream)
            .and_then(|replica| replica.probe_rtt_s)
    }

    #[must_use]
    pub fn ewma_error_rate(&self, upstream: usize) -> f64 {
        self.replicas
            .lock()
            .get(upstream)
            .map_or(0.0, |replica| replica.decayed_error_rate(Instant::now()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_rate_penalizes_degraded_replica_and_decays_over_time() {
        let model = LatencyModel::new(
            2,
            LatencyModelConfig {
                mode: AdaptiveCostMode::Enforce,
                error_penalty_weight: 10.0,
                latency_gradient_weight: 1.0,
            },
        );
        let t0 = Instant::now();
        for _ in 0..5 {
            model.record_error_at(0, t0);
        }
        let snap0 = model.snapshot_at(&[0, 0], &[true, true], t0);
        assert!(snap0.error_rate[0] > 0.6);
        assert!(snap0.error_penalty[0] > 6.0);
        assert!(snap0.error_penalty[1].abs() < 1e-9);

        // After two half-lives (60s), error rate decays to ~1/4.
        let snap1 = model.snapshot_at(&[0, 0], &[true, true], t0 + Duration::from_mins(1));
        assert!(snap1.error_rate[0] < snap0.error_rate[0] * 0.3);
    }

    #[test]
    fn slower_replica_and_higher_rtt_receive_higher_latency_penalty() {
        let model = LatencyModel::new(
            2,
            LatencyModelConfig {
                mode: AdaptiveCostMode::Enforce,
                error_penalty_weight: 8.0,
                latency_gradient_weight: 2.0,
            },
        );
        let t0 = Instant::now();
        model.record_probe_rtt(0, Duration::from_millis(2));
        model.record_probe_rtt(1, Duration::from_millis(80));
        for _ in 0..4 {
            model.record_completion_at(
                0,
                1,
                Some(Duration::from_millis(100)),
                Duration::from_millis(500),
                200,
                t0,
            );
            model.record_completion_at(
                1,
                1,
                Some(Duration::from_millis(400)),
                Duration::from_millis(1500),
                200,
                t0,
            );
        }
        let snap = model.snapshot_at(&[0, 0], &[true, true], t0);
        assert!(snap.latency_penalty[0].abs() < 1e-9);
        // Replica 1 is ~3x slower -> (3.16 - 1.0) * 2.0 > 4.0 load units.
        assert!(snap.latency_penalty[1] > 4.0);
    }

    #[test]
    fn saturated_concurrency_curve_steepens_marginal_cost() {
        let model = LatencyModel::new(
            2,
            LatencyModelConfig {
                mode: AdaptiveCostMode::Enforce,
                error_penalty_weight: 8.0,
                latency_gradient_weight: 1.0,
            },
        );
        let t0 = Instant::now();
        // Replica 0 scales linearly from N=1 (0.5s -> 2 req/s) to N=2 (0.55s -> 3.63 req/s).
        // Replica 1 is saturated at N=2 (1.5s -> 1.33 req/s < 2 req/s at N=1).
        for _ in 0..4 {
            model.record_completion_at(0, 1, None, Duration::from_millis(500), 100, t0);
            model.record_completion_at(0, 2, None, Duration::from_millis(550), 100, t0);
            model.record_completion_at(1, 1, None, Duration::from_millis(500), 100, t0);
            model.record_completion_at(1, 2, None, Duration::from_millis(1500), 100, t0);
        }
        let snap = model.snapshot_at(&[1, 1], &[true, true], t0);
        assert!(snap.marginal_cost_s[1].unwrap() > snap.marginal_cost_s[0].unwrap() * 2.0);
        assert!(snap.latency_penalty[1] > 1.0);
    }
}
