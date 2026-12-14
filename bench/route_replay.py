#!/usr/bin/env python3
"""Static counterfactual replay for ramjet route-journal JSONL.

Usage:
  docker logs ds4-loadbalancer 2>&1 | python3 route_replay.py -
  python3 route_replay.py trace.log --alphas 1,2,4,8 --caps 8,16,32,64
  python3 route_replay.py trace.log --projected-loads off,on
  python3 route_replay.py trace.log --horizons inf,60,300,900
  python3 route_replay.py trace.log --affinity-bases absolute,marginal,relative

The journal deliberately excludes prompts and fingerprints. Replay therefore
holds each observed cache-overlap/load snapshot fixed and asks which upstream
another alpha/affinity cap would have chosen. It does not simulate how changed
placements would alter future cache contents or overlapping request lifetimes.

Journal v11 records the age of every served leading block per candidate, so
`--horizons` re-scores each decision as if blocks older than the given horizon
(seconds, or `inf`) had already been evicted. It replays the LB's own step
model; it cannot see the engine's real free queue.

Journal v14 records the affinity basis. `--affinity-bases` re-scores under
`absolute` (overlap, capped), `marginal` (overlap above the least-warm
healthy candidate, capped), or `relative` (the warmest healthy candidate's
capped overlap, less how far this candidate trails it, capped). Healthy
candidates in a record are exactly the model's serving replicas, so this
reproduces the router's peer-group floor and leader, except that a long-prompt
lane also marks its protected replicas unhealthy; those records replay with
the lane members' floor and leader.
"""

import argparse
import functools
import json
import math
import statistics
import sys


MARKER = "[route_journal] "


def parse_numbers(raw, cast):
    values = [cast(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(not math.isfinite(float(value)) or value < 0 for value in values):
        raise argparse.ArgumentTypeError("values must be finite and non-negative")
    return values


def parse_horizons(raw):
    """Comma-separated horizons in seconds; `inf` means no eviction."""
    values = []
    for item in raw.split(","):
        label = item.strip().lower()
        if not label:
            continue
        if label == "inf":
            value = None
        else:
            try:
                seconds = float(label)
            except ValueError as error:
                raise argparse.ArgumentTypeError(
                    "horizons must be inf or finite non-negative seconds"
                ) from error
            if not math.isfinite(seconds) or seconds < 0:
                raise argparse.ArgumentTypeError(
                    "horizons must be inf or finite non-negative seconds"
                )
            value = int(round(seconds * 1000))
        if value not in values:
            values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("horizons must include inf or a value in seconds")
    return values


def horizon_label(horizon_ms):
    return "inf" if horizon_ms is None else f"{horizon_ms / 1000:g}"


AFFINITY_BASES = ("absolute", "marginal", "relative")


def parse_affinity_bases(raw):
    values = []
    for item in raw.split(","):
        label = item.strip().lower()
        if not label:
            continue
        if label not in AFFINITY_BASES:
            raise argparse.ArgumentTypeError(
                "affinity bases must be a comma-separated subset of absolute,marginal,relative"
            )
        if label not in values:
            values.append(label)
    if not values:
        raise argparse.ArgumentTypeError(
            "affinity bases must include absolute, marginal, or relative"
        )
    return values


def recorded_affinity_basis(record):
    """Basis the router scored with; journals before v14 were always absolute."""
    return record.get("affinity_basis", "absolute")


def marginal_floor(candidates, overlaps):
    """Overlap of the least-warm healthy candidate, or zero if none is healthy."""
    healthy = [overlaps[candidate["upstream"]] for candidate in candidates if candidate["healthy"]]
    return min(healthy, default=0)


def relative_lead(candidates, overlaps):
    """Overlap of the warmest healthy candidate, or zero if none is healthy."""
    healthy = [overlaps[candidate["upstream"]] for candidate in candidates if candidate["healthy"]]
    return max(healthy, default=0)


def credited_affinity(basis, overlap, candidates, overlaps, cap):
    """Mirror of the router's credited_affinity for one candidate."""
    if basis == "marginal":
        return min(max(overlap - marginal_floor(candidates, overlaps), 0), cap)
    if basis == "relative":
        lead = relative_lead(candidates, overlaps)
        return max(min(lead, cap) - min(max(lead - overlap, 0), cap), 0)
    return min(overlap, cap)


def affinity_horizon_outcome(record):
    value = record.get("affinity_horizon")
    if value is None:
        return "legacy"
    if isinstance(value, dict) and isinstance(value.get("outcome"), str):
        return value["outcome"]
    return "invalid"


def _affinity_horizon_mode(record):
    value = record.get("affinity_horizon")
    return value.get("mode") if isinstance(value, dict) else None


def _valid_age_runs(ages):
    return isinstance(ages, list) and all(
        isinstance(run, list)
        and len(run) == 2
        and all(type(item) is int and item >= 0 for item in run)
        for run in ages
    )


def raw_overlap(record, candidate):
    """Structural served overlap regardless of age.

    Under an enforced horizon the journal's `overlap_blocks` is already the
    fresh count, and the trimmed remainder is in `stale_blocks`.
    """
    overlap = candidate["overlap_blocks"]
    if _affinity_horizon_mode(record) == "enforce":
        stale = candidate.get("stale_blocks", 0)
        if type(stale) is not int or stale < 0:
            raise ValueError(
                f"route-journal seq {record.get('seq', 'unknown')} candidate "
                f"{candidate.get('upstream', 'unknown')}: enforce records need a "
                "non-negative integer stale_blocks"
            )
        overlap += stale
    return overlap


def credited_overlap(record, candidate, horizon_ms):
    """Leading served blocks no older than `horizon_ms`; `None` keeps them all."""
    overlap = raw_overlap(record, candidate)
    if horizon_ms is None:
        return overlap
    ages = candidate.get("overlap_ages_ms")
    if not _valid_age_runs(ages):
        raise ValueError(
            f"route-journal seq {record.get('seq', 'unknown')} candidate "
            f"{candidate.get('upstream', 'unknown')}: horizon replay requires "
            "overlap_ages_ms (journal v11 or newer)"
        )
    fresh = 0
    for blocks, age_ms in ages:
        if age_ms > horizon_ms:
            break
        fresh += blocks
    return min(fresh, overlap)


def affinity_horizon_record_mismatch(record):
    """Whether a v11 record's credited overlap disagrees with its own ages."""
    observation = record.get("affinity_horizon")
    if not isinstance(observation, dict):
        return False
    cap = record.get("max_affinity_blocks")
    if type(cap) is not int or cap < 0:
        return True
    enforce = observation.get("mode") == "enforce"
    basis = recorded_affinity_basis(record)
    if basis not in AFFINITY_BASES:
        return True
    lane = record.get("long_request_lane")
    lane_restricted = isinstance(lane, dict) and lane.get("outcome") in {"lane", "excluded"}
    try:
        candidates = record.get("candidates", [])
        expected_overlaps = {}
        for candidate in candidates:
            if enforce:
                horizon_ms = candidate.get("horizon_ms")
                if horizon_ms is not None and (type(horizon_ms) is not int or horizon_ms < 0):
                    return True
                expected = credited_overlap(record, candidate, horizon_ms)
            else:
                expected = raw_overlap(record, candidate)
            if candidate["overlap_blocks"] != expected:
                return True
            expected_overlaps[candidate["upstream"]] = expected
        if basis != "absolute" and lane_restricted:
            # The router's peers included replicas the lane later fenced.
            return False
        for candidate in candidates:
            expected = credited_affinity(
                basis, expected_overlaps[candidate["upstream"]], candidates, expected_overlaps, cap
            )
            if candidate["affinity_blocks"] != expected:
                return True
    except (KeyError, TypeError, ValueError):
        return True
    return False


def parse_projected_loads(raw):
    labels = {"off": False, "on": True}
    values = []
    for item in raw.split(","):
        label = item.strip().lower()
        if not label:
            continue
        if label not in labels:
            raise argparse.ArgumentTypeError(
                "projected loads must be a comma-separated subset of off,on"
            )
        value = labels[label]
        if value not in values:
            values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("projected loads must include off or on")
    return values


def records(lines):
    for line_number, raw in enumerate(lines, 1):
        line = raw.strip()
        if MARKER in line:
            line = line.split(MARKER, 1)[1]
        elif not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"line {line_number}: invalid journal JSON: {error}") from error
        if not isinstance(record, dict):
            continue
        version = record.get("v")
        if (
            type(version) is int
            and version in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
            and record.get("event") in ("start", "finish")
        ):
            yield record


def session_affinity_outcome(record):
    value = record.get("session_affinity")
    if value is None:
        return "legacy"
    if isinstance(value, dict) and isinstance(value.get("outcome"), str):
        return value["outcome"]
    return "invalid"


def _session_affinity_decision(record, alpha=None, bonus_blocks=None, max_load_delta=None):
    """Independently reproduce a journal-v5 session-affinity observation."""
    observation = record.get("session_affinity")
    if observation is None:
        return "legacy", None
    if not isinstance(observation, dict) or observation.get("policy_version") != 1:
        return "invalid_decision", None
    observed = observation.get("outcome")
    if observed in ("missing_session", "invalid_session"):
        if any(observation.get(field) is not None for field in ("primary", "secondary", "target")):
            return "invalid_decision", None
        return observed, None

    def nonnegative_int(value):
        return type(value) is int and value >= 0

    candidates = record.get("candidates")
    primary = observation.get("primary")
    secondary = observation.get("secondary")
    chosen = record.get("chosen")
    if (
        not isinstance(candidates, list)
        or len(candidates) < 2
        or not all(isinstance(candidate, dict) for candidate in candidates)
        or not all(nonnegative_int(value) for value in (primary, secondary, chosen))
        or primary == secondary
    ):
        return "invalid_decision", None
    states = {}
    for candidate in candidates:
        index = candidate.get("upstream")
        if (
            not nonnegative_int(index)
            or index in states
            or type(candidate.get("healthy")) is not bool
            or not all(
                nonnegative_int(candidate.get(field))
                for field in ("overlap_blocks", "affinity_blocks", "load_units")
            )
        ):
            return "invalid_decision", None
        states[index] = candidate
    if (
        set(states) != set(range(len(states)))
        or primary not in states
        or secondary not in states
        or chosen not in states
    ):
        return "invalid_decision", None

    alpha = record.get("alpha") if alpha is None else alpha
    bonus_blocks = observation.get("bonus_blocks") if bonus_blocks is None else bonus_blocks
    max_load_delta = (
        observation.get("max_load_delta") if max_load_delta is None else max_load_delta
    )
    if (
        not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or alpha < 0
        or not nonnegative_int(bonus_blocks)
        or not nonnegative_int(max_load_delta)
    ):
        return "invalid_decision", None

    healthy_loads = [state["load_units"] for state in states.values() if state["healthy"]]
    if not healthy_loads:
        return "no_healthy_upstream", None
    admitted_load = min(healthy_loads) + max_load_delta
    if states[primary]["healthy"] and states[primary]["load_units"] <= admitted_load:
        target = primary
        target_kind = "primary"
    elif states[secondary]["healthy"] and states[secondary]["load_units"] <= admitted_load:
        target = secondary
        target_kind = "secondary_load" if states[primary]["healthy"] else "secondary_health"
    elif not states[primary]["healthy"] and not states[secondary]["healthy"]:
        return "no_healthy_assigned_pair", None
    else:
        return "kept_assigned_pair_load_gated", None

    already = {
        "primary": "approximate_already_primary",
        "secondary_health": "approximate_already_secondary_primary_unhealthy",
        "secondary_load": "approximate_already_secondary_primary_load_gated",
    }
    preferred = {
        "primary": "would_prefer_primary",
        "secondary_health": "would_prefer_secondary_primary_unhealthy",
        "secondary_load": "would_prefer_secondary_primary_load_gated",
    }
    if chosen == target:
        return already[target_kind], target

    target_state = states[target]
    chosen_state = states[chosen]
    target_score = (
        target_state["affinity_blocks"] - float(alpha) * target_state["load_units"] + bonus_blocks
    )
    chosen_score = chosen_state["affinity_blocks"] - float(alpha) * chosen_state["load_units"]
    if target_state["healthy"] != chosen_state["healthy"]:
        target_wins = target_state["healthy"]
    elif target_score != chosen_score:
        target_wins = target_score > chosen_score
    elif target_state["overlap_blocks"] != chosen_state["overlap_blocks"]:
        target_wins = target_state["overlap_blocks"] > chosen_state["overlap_blocks"]
    else:
        rotation = record.get("rotation")
        if not nonnegative_int(rotation):
            return "invalid_decision", None
        count = len(states)
        target_wins = (target + rotation) % count < (chosen + rotation) % count
    return (preferred[target_kind] if target_wins else "kept_score"), target


def session_affinity_choice(record, alpha=None, bonus_blocks=None, max_load_delta=None):
    return _session_affinity_decision(record, alpha, bonus_blocks, max_load_delta)[0]


def choose(
    record,
    alpha,
    cap,
    tie_break=None,
    projected_load=False,
    horizon_ms=None,
    affinity_basis=None,
):
    candidates = record["candidates"]
    rotation = record.get("rotation", 0)
    count = len(candidates)
    if count == 0:
        return None
    tie_break = tie_break or record.get("score_tie_break", "load-neutral")
    scored_loads = {}
    overlaps = {
        candidate["upstream"]: credited_overlap(record, candidate, horizon_ms)
        for candidate in candidates
    }
    basis = affinity_basis or recorded_affinity_basis(record)
    affinities = {
        upstream: credited_affinity(basis, overlap, candidates, overlaps, cap)
        for upstream, overlap in overlaps.items()
    }
    for candidate in candidates:
        load = candidate["load_units"]
        if projected_load:
            request_load = candidate.get("request_load_units")
            if type(request_load) is not int or request_load <= 0:
                raise ValueError(
                    f"route-journal seq {record.get('seq', 'unknown')} candidate "
                    f"{candidate.get('upstream', 'unknown')}: projected-load replay "
                    "requires a positive integer request_load_units"
                )
            load += request_load - 1
        scored_loads[candidate["upstream"]] = load

    def compare(left, right):
        left_healthy = bool(left["healthy"])
        right_healthy = bool(right["healthy"])
        if left_healthy != right_healthy:
            return -1 if left_healthy else 1
        left_load = scored_loads[left["upstream"]]
        right_load = scored_loads[right["upstream"]]
        left_overlap = overlaps[left["upstream"]]
        right_overlap = overlaps[right["upstream"]]
        left_score = affinities[left["upstream"]] - alpha * left_load
        right_score = affinities[right["upstream"]] - alpha * right_load
        if left_score != right_score:
            return -1 if left_score > right_score else 1
        if left_overlap != right_overlap and (tie_break == "overlap" or left_load == right_load):
            return -1 if left_overlap > right_overlap else 1
        left_rotation = (left["upstream"] + rotation) % count
        right_rotation = (right["upstream"] + rotation) % count
        if left_rotation == right_rotation:
            return 0
        return -1 if left_rotation < right_rotation else 1

    return sorted(candidates, key=functools.cmp_to_key(compare))[0]["upstream"]


def replay(
    starts,
    finishes,
    alphas,
    caps,
    tie_break=None,
    session_bonus_blocks=None,
    session_max_load_delta=None,
    projected_loads=None,
    horizons=None,
    affinity_bases=None,
):
    paired_records = [
        (record, finishes[record["seq"]])
        for record in starts
        if record["seq"] in finishes
    ]
    complete_records = [
        (start, finish)
        for start, finish in paired_records
        if finish.get("result") == "complete"
    ]

    def was_warm(start):
        served = start.get("served_chosen", start.get("chosen"))
        candidate = next(
            (item for item in start["candidates"] if item["upstream"] == served),
            None,
        )
        return candidate is not None and candidate["overlap_blocks"] > 0

    warm_finishes = [finish for start, finish in complete_records if was_warm(start)]
    cold_finishes = [finish for start, finish in complete_records if not was_warm(start)]

    def median_field(items, field):
        values = [item[field] for item in items if item.get(field) is not None]
        return round(statistics.median(values), 1) if values else None

    def true_ttft(items):
        return median_field([item for item in items if item.get("v", 1) >= 3], "ttft_ms")

    def first_byte(items):
        values = []
        for item in items:
            value = item.get("first_byte_ms")
            if value is None and item.get("v", 1) < 3:
                # v1/v2 called the first response byte "ttft_ms".
                value = item.get("ttft_ms")
            if value is not None:
                values.append(value)
        return round(statistics.median(values), 1) if values else None

    def cache_hit(items):
        prompt_tokens = sum(item.get("prompt_tokens") or 0 for item in items)
        cached_tokens = sum(item.get("cached_tokens") or 0 for item in items)
        return round(100 * cached_tokens / prompt_tokens, 1) if prompt_tokens else None

    rows = []
    policies = [None] if projected_loads is None else projected_loads
    horizon_policies = [None] if horizons is None else horizons
    basis_policies = [None] if affinity_bases is None else affinity_bases
    horizon_mismatches = sum(affinity_horizon_record_mismatch(record) for record in starts)
    for alpha in alphas:
        for cap in caps:
            for projected_load, horizon_ms, affinity_basis in (
                (projected_load, horizon_ms, affinity_basis)
                for projected_load in policies
                for horizon_ms in horizon_policies
                for affinity_basis in basis_policies
            ):
                choices = []
                agreements = 0
                overlaps = []
                loads = []
                for record in starts:
                    selected = choose(
                        record,
                        alpha,
                        cap,
                        tie_break,
                        projected_load=bool(projected_load),
                        horizon_ms=horizon_ms,
                        affinity_basis=affinity_basis,
                    )
                    if selected is None:
                        continue
                    choices.append(selected)
                    agreements += selected == record.get("chosen")
                    candidate = next(item for item in record["candidates"] if item["upstream"] == selected)
                    overlaps.append(credited_overlap(record, candidate, horizon_ms))
                    loads.append(candidate["load_units"])
                route_counts = {str(route): choices.count(route) for route in sorted(set(choices))}
                session_replayed = [
                    session_affinity_choice(
                        record,
                        alpha=alpha,
                        bonus_blocks=session_bonus_blocks,
                        max_load_delta=session_max_load_delta,
                    )
                    for record in starts
                ]
                session_record_replayed = [_session_affinity_decision(record) for record in starts]
                paired = [finish for _, finish in paired_records]
                complete = [finish for _, finish in complete_records]
                durations = [record["duration_ms"] for record in complete if record.get("duration_ms") is not None]
                prompt_tokens = sum(record.get("prompt_tokens") or 0 for record in complete)
                cached_tokens = sum(record.get("cached_tokens") or 0 for record in complete)
                row = {
                    "alpha": alpha,
                    "cap": cap,
                    "tie_break": tie_break or "observed",
                    "requests": len(choices),
                    "agreement_pct": round(100 * agreements / len(choices), 1) if choices else None,
                    "counterfactual_migrations": len(choices) - agreements,
                    "route_counts": route_counts,
                    "exact_canary_counts": {
                        str(cohort): sum(
                            1 for record in starts if record.get("exact_canary", "legacy") == cohort
                        )
                        for cohort in sorted(
                            {record.get("exact_canary", "legacy") for record in starts}
                        )
                    },
                    "session_affinity_counts": {
                        str(outcome): sum(
                            1
                            for record in starts
                            if session_affinity_outcome(record) == outcome
                        )
                        for outcome in sorted(
                            {session_affinity_outcome(record) for record in starts}
                        )
                    },
                    "session_affinity_replay_counts": {
                        str(outcome): session_replayed.count(outcome)
                        for outcome in sorted(set(session_replayed))
                    },
                    "session_affinity_record_mismatches": sum(
                        (
                            session_affinity_outcome(record),
                            (record.get("session_affinity") or {}).get("target"),
                        )
                        != reproduced
                        for record, reproduced in zip(starts, session_record_replayed, strict=True)
                    ),
                    "affinity_horizon_counts": {
                        str(outcome): sum(
                            1 for record in starts if affinity_horizon_outcome(record) == outcome
                        )
                        for outcome in sorted({affinity_horizon_outcome(record) for record in starts})
                    },
                    "affinity_horizon_record_mismatches": horizon_mismatches,
                    "mean_overlap_blocks": round(sum(overlaps) / len(overlaps), 2) if overlaps else None,
                    "mean_observed_load_units": round(sum(loads) / len(loads), 2) if loads else None,
                    "paired_finishes": len(paired),
                    "observed_complete": len(complete),
                    "observed_first_byte_ms_median": first_byte(complete),
                    "observed_ttft_ms_median": true_ttft(complete),
                    "observed_ttft_samples": sum(
                        1
                        for record in complete
                        if record.get("v", 1) >= 3 and record.get("ttft_ms") is not None
                    ),
                    "observed_duration_ms_median": round(statistics.median(durations), 1) if durations else None,
                    "observed_cache_hit_pct": round(100 * cached_tokens / prompt_tokens, 1)
                    if prompt_tokens
                    else None,
                    "observed_warm_complete": len(warm_finishes),
                    "observed_cold_complete": len(cold_finishes),
                    "observed_warm_ttft_ms_median": true_ttft(warm_finishes),
                    "observed_cold_ttft_ms_median": true_ttft(cold_finishes),
                    "observed_warm_cache_hit_pct": cache_hit(warm_finishes),
                    "observed_cold_cache_hit_pct": cache_hit(cold_finishes),
                }
                if projected_load is not None:
                    row["projected_load"] = projected_load
                if horizons is not None:
                    row["horizon_s"] = horizon_label(horizon_ms)
                if affinity_bases is not None:
                    row["affinity_basis"] = affinity_basis
                rows.append(row)
    return rows


def choose_sticky_until_saturated(record, tau_load_units, affinity_threshold=0.5):
    """Offline counterfactual replay of llm-d's sticky-until-saturated policy.

    A candidate qualifies as sticky when healthy, its estimated prefix hit rate
    meets `affinity_threshold`, and its active load is at most `tau_load_units`.
    Past saturation, affinity is ignored and the least-loaded healthy candidate wins.
    """
    candidates = record.get("candidates", [])
    if not candidates:
        return None
    request_bytes = max(int(record.get("request_bytes") or 0), 1)
    chunk_bytes = max(int(record.get("chunk_bytes") or 2048), 1)
    rotation = int(record.get("rotation") or 0)
    count = len(candidates)

    def hit_rate(c):
        return min(c["overlap_blocks"] * chunk_bytes, request_bytes) / request_bytes

    def is_sticky(c):
        return (
            c["healthy"]
            and c["overlap_blocks"] > 0
            and hit_rate(c) >= affinity_threshold
            and c["load_units"] <= tau_load_units
        )

    any_sticky = any(is_sticky(c) for c in candidates)

    def sort_key(c):
        lookahead = c["load_units"] + c.get("request_load_units", 1)
        return (
            not c["healthy"],
            not is_sticky(c) if any_sticky else False,
            lookahead,
            -c["overlap_blocks"],
            (c["upstream"] + rotation) % count,
        )

    return min(candidates, key=sort_key)["upstream"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="journal/log file, or - for stdin")
    parser.add_argument("--alphas", default="1,2,4,8")
    parser.add_argument("--caps", default="8,16,32,64")
    parser.add_argument("--endpoint", help="only replay starts with this endpoint label")
    parser.add_argument("--min-request-bytes", type=int, default=0)
    parser.add_argument("--max-request-bytes", type=int)
    parser.add_argument(
        "--exact-canary",
        choices=("disabled", "treatment", "control", "missing_session", "invalid_session", "legacy"),
        help="only replay one bounded exact-canary cohort; legacy selects records without one",
    )
    parser.add_argument(
        "--session-affinity",
        choices=(
            "missing_session",
            "invalid_session",
            "approximate_already_primary",
            "approximate_already_secondary_primary_unhealthy",
            "approximate_already_secondary_primary_load_gated",
            "would_prefer_primary",
            "would_prefer_secondary_primary_unhealthy",
            "would_prefer_secondary_primary_load_gated",
            "kept_assigned_pair_load_gated",
            "kept_score",
            "no_healthy_assigned_pair",
            "no_healthy_upstream",
            "invalid_decision",
            "legacy",
            "invalid",
        ),
        help="only replay one bounded session-affinity outcome; legacy selects pre-v5 records",
    )
    parser.add_argument(
        "--session-bonus-blocks",
        type=int,
        help="override the recorded session bonus for static counterfactual replay",
    )
    parser.add_argument(
        "--session-max-load-delta",
        type=int,
        help="override the recorded session load delta for static counterfactual replay",
    )
    parser.add_argument(
        "--tie-break",
        choices=("observed", "overlap", "load-neutral"),
        default="observed",
        help="score-equality policy; observed follows each journal version/record",
    )
    parser.add_argument(
        "--projected-loads",
        type=parse_projected_loads,
        help=(
            "explicitly sweep off,on projected-load scoring; when on, score each "
            "candidate with load_units + request_load_units - 1"
        ),
    )
    parser.add_argument(
        "--horizons",
        type=parse_horizons,
        help=(
            "sweep eviction horizons in seconds (inf for none); credits only served "
            "leading blocks no older than the horizon, from journal v11 block ages"
        ),
    )
    parser.add_argument(
        "--affinity-bases",
        type=parse_affinity_bases,
        help=(
            "sweep absolute,marginal affinity scoring; marginal credits only overlap "
            "above the least-warm healthy candidate before the cap"
        ),
    )
    parser.add_argument(
        "--sticky-tau-load-units",
        type=float,
        help=(
            "also evaluate llm-d sticky-until-saturated counterfactual at this active "
            "load-unit saturation ceiling (reports summary line after linear sweep)"
        ),
    )
    parser.add_argument(
        "--sticky-affinity-threshold",
        type=float,
        default=0.5,
        help="minimum estimated hit fraction (0..1) for --sticky-tau-load-units",
    )
    parser.add_argument("--json", action="store_true", help="emit one JSON object per policy")
    args = parser.parse_args(argv)
    if args.session_bonus_blocks is not None and args.session_bonus_blocks < 0:
        parser.error("--session-bonus-blocks must be non-negative")
    if args.session_max_load_delta is not None and args.session_max_load_delta < 0:
        parser.error("--session-max-load-delta must be non-negative")
    alphas = parse_numbers(args.alphas, float)
    caps = parse_numbers(args.caps, int)
    source = sys.stdin if args.trace == "-" else open(args.trace, encoding="utf-8", errors="replace")
    try:
        parsed = list(records(source))
    finally:
        if source is not sys.stdin:
            source.close()
    starts = [record for record in parsed if record["event"] == "start"]
    finishes = {record["seq"]: record for record in parsed if record["event"] == "finish"}
    starts = [
        record
        for record in starts
        if (args.endpoint is None or record.get("endpoint") == args.endpoint)
        and record.get("request_bytes", 0) >= args.min_request_bytes
        and (args.max_request_bytes is None or record.get("request_bytes", 0) <= args.max_request_bytes)
        and (
            args.exact_canary is None
            or record.get("exact_canary", "legacy") == args.exact_canary
        )
        and (
            args.session_affinity is None
            or session_affinity_outcome(record) == args.session_affinity
        )
    ]
    sequences = {record["seq"] for record in starts}
    finishes = {sequence: record for sequence, record in finishes.items() if sequence in sequences}
    if not starts:
        raise SystemExit("no v1 route-journal start records found")
    tie_break = None if args.tie_break == "observed" else args.tie_break
    try:
        rows = replay(
            starts,
            finishes,
            alphas,
            caps,
            tie_break,
            args.session_bonus_blocks,
            args.session_max_load_delta,
            args.projected_loads,
            args.horizons,
            args.affinity_bases,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.json:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
    else:
        projected_header = " projected" if args.projected_loads is not None else ""
        horizon_header = " horizon_s" if args.horizons is not None else ""
        basis_header = "    basis" if args.affinity_bases is not None else ""
        print(
            f"alpha cap{projected_header}{horizon_header}{basis_header} requests agree% moves routes mean_overlap "
            "mean_load paired first_byte ttft_ms cache% warm/cold warm_ttft cold_ttft"
        )
        for row in rows:
            routes = ",".join(f"{key}:{value}" for key, value in row["route_counts"].items())
            projected_value = (
                f" {'on' if row['projected_load'] else 'off':>9}"
                if args.projected_loads is not None
                else ""
            )
            horizon_value = (
                f" {row['horizon_s']:>9}" if args.horizons is not None else ""
            )
            basis_value = (
                f" {row['affinity_basis']:>8}" if args.affinity_bases is not None else ""
            )
            print(
                f"{row['alpha']:>5g} {row['cap']:>3}{projected_value}{horizon_value}{basis_value} {row['requests']:>8} "
                f"{row['agreement_pct']:>6.1f} {row['counterfactual_migrations']:>5} {routes:>12} "
                f"{row['mean_overlap_blocks']:>12.2f} {row['mean_observed_load_units']:>9.2f} "
                f"{row['paired_finishes']:>6} "
                f"{row['observed_first_byte_ms_median'] if row['observed_first_byte_ms_median'] is not None else '-':>10} "
                f"{row['observed_ttft_ms_median'] if row['observed_ttft_ms_median'] is not None else '-':>7} "
                f"{row['observed_cache_hit_pct'] if row['observed_cache_hit_pct'] is not None else '-':>6} "
                f"{row['observed_warm_complete']}/{row['observed_cold_complete']:<5} "
                f"{row['observed_warm_ttft_ms_median'] if row['observed_warm_ttft_ms_median'] is not None else '-':>9} "
                f"{row['observed_cold_ttft_ms_median'] if row['observed_cold_ttft_ms_median'] is not None else '-':>9}"
            )
    if args.sticky_tau_load_units is not None:
        sticky_choices = [
            choose_sticky_until_saturated(
                record, args.sticky_tau_load_units, args.sticky_affinity_threshold
            )
            for record in starts
        ]
        sticky_valid = [
            (rec, choice) for rec, choice in zip(starts, sticky_choices) if choice is not None
        ]
        agree = sum(1 for rec, choice in sticky_valid if choice == rec.get("chosen"))
        sticky_counts = {
            str(u): sum(1 for _, c in sticky_valid if c == u)
            for u in sorted({c for _, c in sticky_valid})
        }
        sticky_row = {
            "policy": "sticky_until_saturated",
            "tau_load_units": args.sticky_tau_load_units,
            "affinity_threshold": args.sticky_affinity_threshold,
            "requests": len(sticky_valid),
            "agreement_pct": round(100 * agree / len(sticky_valid), 1) if sticky_valid else None,
            "counterfactual_migrations": len(sticky_valid) - agree,
            "route_counts": sticky_counts,
        }
        if args.json:
            print(json.dumps(sticky_row, sort_keys=True))
        else:
            routes = ",".join(f"{k}:{v}" for k, v in sticky_counts.items())
            print(
                f"sticky_until_saturated(tau={args.sticky_tau_load_units:g},thr={args.sticky_affinity_threshold:g}): "
                f"requests={sticky_row['requests']} agree%={sticky_row['agreement_pct']} "
                f"moves={sticky_row['counterfactual_migrations']} routes={routes}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
