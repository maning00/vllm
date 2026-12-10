# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer L1 operator counters and latest per-engine gauges."""

import threading
from bisect import bisect_left
from enum import StrEnum
from itertools import product
from typing import TYPE_CHECKING, Any

import msgspec

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.request import Request

    from .native import PlacementReplica

logger = init_logger(__name__)

# Integer microsecond upper bounds, with four bins per power of two.
BOUNDS_US = sorted(
    {(4 + i) << shift for shift in range(24) for i in range(4)} | {1, 2, 3}
)
BINS = tuple(map(str, BOUNDS_US)) + ("inf",)
TIMERS = ("scheduler_step", "grant_unix", "grant_tcp")
OUTCOMES = {
    "outcome": (
        "granted",
        "missing_keys",
        "gate_refusal",
        "busy_deadline",
        "transport_failure",
        "refused",
        "withdrawn",
    )
}
Definitions = dict[str, tuple[str, dict[str, tuple[str, ...]]]]


class ReadFailure(StrEnum):
    DEADLINE_BEFORE_POST = "deadline_before_post"
    DEADLINE_AFTER_POST = "deadline_after_post"
    STATUS_FAILED = "status_failed"
    EXCEPTION = "exception"
    QUEUE_FULL = "queue_full"
    OWNER_CHANGED = "owner_changed"
    CANCELLED = "cancelled"


RDMA_FAILURE_REASONS = tuple(reason.value for reason in ReadFailure)
OWNER_ROLES = ("full", "decode")
TRANSPORT_LABELS: dict[str, tuple[str, ...]] = {
    "transport": ("ipc", "rdma"),
    "owner_role": OWNER_ROLES,
}
# Label vocabularies are closed; peer identities never enter the payload.
COUNTERS: Definitions = {
    "grant_attempts": ("Logical per-owner grant attempts.", {}),
    "grant_outcomes": ("Terminal logical grant outcomes.", OUTCOMES),
    "grant_blocks": ("Requested blocks by terminal grant outcome.", OUTCOMES),
    "grant_recomputed_tokens": (
        "Prompt tokens dispatched for recomputation by grant outcome.",
        OUTCOMES,
    ),
    "hit_tokens": (
        "Prompt cache tokens used by source.",
        {"source": ("own_rank", "ipc", "rdma")},
    ),
    "latency_observations": (
        "Observations in disjoint microsecond bins.",
        {"timer": TIMERS, "upper_us": BINS},
    ),
    "reader_cleanup_before_drain_violations": (
        "Submitted RDMA cleanups before the drain witness.",
        {},
    ),
    "reader_cancelled_grants": (
        "Scheduler cancellations of accepted grants.",
        {
            "reason": (
                "superseded",
                "zero_tokens",
                "not_allocated",
                "request_finished",
                "invalid_block",
            )
        },
    ),
    "worker_ipc_grants": ("Grants submitted to the IPC copy stream.", {}),
    "reader_drained_cleanups": ("Logical cleanups after submitted DMA drained.", {}),
    "reader_unsubmitted_cancellations": (
        "Logical cancellations of accepted, unsubmitted grants.",
        {},
    ),
    "owner_drained_cleanups": ("Drained cleanups retiring a live pinned grant.", {}),
    "owner_unsubmitted_cancellations": (
        "Cancellations retiring a live pinned grant.",
        {},
    ),
    "owner_missing_pin_violations": (
        "Grant block references already unpinned during retirement.",
        {},
    ),
    "owner_cleanup_without_pin_violations": (
        "Logical cleanups without a live pinned grant (duplicate or late).",
        {},
    ),
    "owner_expired_pins": ("Pinned grants retired by lease expiry before cleanup.", {}),
    "feed_frames_applied": ("Placement frames applied to mapped reader slots.", {}),
    "feed_invalidations": ("Slot invalidation records received.", {}),
    "feed_losses": ("Feed connections lost after receiving a valid envelope.", {}),
    "feed_sessions_adopted": ("Feed sessions installed by this scheduler.", {}),
    "feed_lag_samples": ("Nonnegative relay receive to reader apply samples.", {}),
    "feed_lag_us": ("Sum of sampled relay receive to reader apply microseconds.", {}),
    "feed_negative_lag_samples": (
        "Lag samples discarded for negative clock difference.",
        {},
    ),
    "reader_lookups": ("Peer prefix lookups, including retries.", {}),
    "reader_tokens": ("Selected peer prefix tokens.", TRANSPORT_LABELS),
    "reader_granted_blocks": (
        "Blocks in selected grants, including repeated block IDs.",
        {},
    ),
    "reader_truncations": (
        "Candidate plans shortened by a block limit.",
        {
            "reason": ("pin_window", "pin_cap", "protected_cap"),
        },
    ),
    "reader_deadline_fallbacks": ("Requests falling back at the busy deadline.", {}),
    "worker_copy_bytes": ("Bytes submitted to peer copies.", TRANSPORT_LABELS),
    "worker_rdma_reads": ("RDMA receive grants submitted.", {}),
    "worker_rdma_failures": (
        "Failed asynchronous receive requests.",
        {
            "reason": RDMA_FAILURE_REASONS,
            "owner_role": OWNER_ROLES,
        },
    ),
    "owner_rejections": (
        "Owner authorization rejections.",
        {
            "reason": (
                "pin_window",
                "pin_cap",
                "protected_cap",
                "gate",
                "frozen",
                "lease_expiry",
                "missing_peer_key",
                "budget",
            ),
            "stage": ("immediate", "deferred"),
        },
    ),
    "decode_order_blocks": (
        "Blocks examined or moved by decode eviction ordering.",
        {
            "action": ("front", "retired", "scanned"),
        },
    ),
}
GAUGES: Definitions = {
    "scheduler_pending_cleanups": ("Undelivered scheduler cleanup nodes.", {}),
    "worker_pending_cleanups": ("Undelivered worker cleanup nodes.", {}),
    "owner_live_grants": ("Pinned owner grants awaiting retirement.", {}),
    "reader_quarantine_refs": ("Target block references held for uncertain DMA.", {}),
    "reader_rdma_quarantine_disabled": ("RDMA selection disabled by quarantine.", {}),
    "owner_protected_blocks": ("Protected blocks plus admission reserve.", {}),
    "owner_protected_high_water": (
        "Lifetime maximum protected blocks plus reserve.",
        {},
    ),
    "decode_gate_open": ("Whether decode load gates allow new acquires.", {}),
}


def stat_key(name: str, labels: dict[str, str], definitions: Definitions) -> str:
    _, vocabulary = definitions[name]
    if not vocabulary and not labels:
        return name
    if labels.keys() != vocabulary.keys() or any(
        value not in vocabulary[label] for label, value in labels.items()
    ):
        raise ValueError(f"Peer L1 metric {name!r} has invalid labels {labels}.")
    return ",".join((name, *(labels[label] for label in vocabulary)))


WORKER_COUNTERS = tuple(
    ",".join((name, *labels))
    for name, (_, vocabulary) in COUNTERS.items()
    if name.startswith("worker_")
    or name
    in (
        "hit_tokens",
        "reader_drained_cleanups",
        "reader_unsubmitted_cancellations",
        "reader_cleanup_before_drain_violations",
    )
    for labels in product(*vocabulary.values())
    if labels != ("own_rank",)
)


class PeerL1Stats(KVConnectorStats):
    def inc(self, name: str, value: int = 1, **labels: str) -> None:
        key = stat_key(name, labels, COUNTERS)
        counters = self.data.setdefault("counters", {})
        counters[key] = counters.get(key, 0) + value

    def observe_ns(self, timer: str, elapsed: int) -> None:
        bound = BINS[bisect_left(BOUNDS_US, (elapsed + 999) // 1000)]
        key = f"latency_observations,{timer},{bound}"
        counters = self.data.setdefault("counters", {})
        counters[key] = counters.get(key, 0) + 1

    def gauge(self, name: str, value: int) -> None:
        key = stat_key(name, {}, GAUGES)
        self.data.setdefault("gauges", {})[key] = value

    def reset(self) -> None:
        self.data = {}

    def clone_and_reset(self) -> "PeerL1Stats":
        snapshot = PeerL1Stats(self.data)
        self.reset()
        return snapshot

    def aggregate(self, other: KVConnectorStats) -> "PeerL1Stats":
        if not isinstance(other, PeerL1Stats):
            raise TypeError("Peer L1 can only aggregate PeerL1Stats.")
        if values := other.data.get("counters"):
            counters = self.data.setdefault("counters", {})
            for key, value in values.items():
                counters[key] = counters.get(key, 0) + value
        if gauges := other.data.get("gauges"):
            self.data.setdefault("gauges", {}).update(gauges)
        return self

    def reduce(self) -> dict[str, int | float]:
        result = dict(self.data.get("gauges", {}))
        for key, value in self.data.get("counters", {}).items():
            name = key.split(",", 1)[0]
            result[name] = result.get(name, 0) + value
        return result

    def is_empty(self) -> bool:
        return not self.data


class GrantAccounting:
    def __init__(self, stats: PeerL1Stats):
        self.stats = stats
        self.pending: dict[str, dict[int, tuple[int, int]]] = {}
        self.prefixes: dict[str, dict[str, int]] = {}
        self.recompute: dict[str, tuple[Request, int, dict[str, int]]] = {}

    def attempt(self, request_id: str, peer: int, blocks: int, end: int) -> None:
        peers = self.pending.setdefault(request_id, {})
        if peer not in peers:
            self.stats.inc("grant_attempts")
        peers[peer] = blocks, end

    def finish(self, request_id: str, peer: int, outcome: str) -> None:
        peers = self.pending[request_id]
        blocks, end = peers.pop(peer)
        if not peers:
            del self.pending[request_id]
        self.stats.inc("grant_outcomes", outcome=outcome)
        self.stats.inc("grant_blocks", blocks, outcome=outcome)
        if outcome != "withdrawn":
            failed = self.prefixes.setdefault(request_id, {})
            failed[outcome] = max(end, failed.get(outcome, 0))

    def settle(self, request_id: str, outcome: str = "withdrawn") -> None:
        if peers := self.pending.get(request_id):
            for peer in tuple(peers):
                self.finish(request_id, peer, outcome)

    def allocated(self, request: "Request", covered: int) -> None:
        request_id = request.request_id
        self.settle(request_id)
        ends = self.prefixes.pop(request_id, None)
        if ends and max(ends.values()) > covered:
            old = self.recompute.get(request_id)
            if old:
                for outcome, end in old[2].items():
                    ends[outcome] = max(end, ends.get(outcome, 0))
                covered = max(covered, old[1])
            self.recompute[request_id] = request, covered, ends

    def scheduled(self, tokens: dict[str, int]) -> None:
        for key in self.recompute.keys() & tokens.keys():
            request, covered, ends = self.recompute[key]
            start = max(covered, request.num_computed_tokens)
            stop = min(
                request.num_prompt_tokens, request.num_computed_tokens + tokens[key]
            )
            # A failed load takes precedence over overlapping refused alternatives.
            for outcome, end in sorted(
                ends.items(), key=lambda x: (x[0] != "granted", x[1])
            ):
                n = min(end, stop) - start
                if n > 0:
                    self.stats.inc("grant_recomputed_tokens", n, outcome=outcome)
                    start += n
            if stop >= min(request.num_prompt_tokens, max(ends.values())):
                del self.recompute[key]
            else:
                self.recompute[key] = request, max(covered, stop), ends

    def finished(self, request_id: str) -> None:
        self.settle(request_id)
        self.prefixes.pop(request_id, None)
        self.recompute.pop(request_id, None)


class EngineCounterLog:
    def __init__(self, rank: int, instance: str, role: str, indexed: bool):
        self.rank = rank
        self.instance = instance
        self.role = role
        self.mode = "index" if indexed else "direct"
        self.total = PeerL1Stats()
        self.feed: PlacementReplica | None = None
        self.retired_feed: dict[str, int] = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="peer-l1-stats"
        )
        self.thread.start()

    def set_feed(self, feed: "PlacementReplica | None") -> None:
        with self.lock:
            self.retired_feed = self._feed_totals()
            self.feed = feed

    def _feed_totals(self) -> dict[str, int]:
        totals = self.retired_feed.copy()
        if self.feed is not None:
            for key, value in self.feed.feed_stats().items():
                totals[key] = totals.get(key, 0) + value
        return totals

    def feed_totals(self) -> dict[str, int]:
        with self.lock:
            return self._feed_totals()

    def add(self, stats: PeerL1Stats) -> None:
        with self.lock:
            self.total.aggregate(stats)

    def _run(self) -> None:
        while not self.stop.wait(60):
            self.log("periodic")

    def log(self, reason: str) -> None:
        with self.lock:
            counters = self.total.data.get("counters", {}) | self._feed_totals()
            gauges = dict.fromkeys(GAUGES, 0) | self.total.data.get("gauges", {})
        for name, (_, vocabulary) in COUNTERS.items():
            if name != "latency_observations":
                for labels in product(*vocabulary.values()):
                    counters.setdefault(",".join((name, *labels)), 0)
        quantiles = {}
        for timer in TIMERS:
            bins = [counters.get(f"latency_observations,{timer},{b}", 0) for b in BINS]
            n = sum(bins)
            for percentile in (95, 99) if timer == "scheduler_step" else (50, 99):
                rank = (n * percentile + 99) // 100
                bound: int | str | None = None
                for i, count in enumerate(bins):
                    rank -= count
                    if n and rank <= 0:
                        bound = BOUNDS_US[i] if i < len(BOUNDS_US) else "inf"
                        break
                quantiles[f"{timer}_p{percentile}_us"] = bound
        payload = dict(
            rank=self.rank,
            instance=self.instance,
            role=self.role,
            mode=self.mode,
            reason=reason,
            counters=counters,
            gauges=gauges,
            quantiles=quantiles,
        )
        logger.info("peer_l1_engine %s", msgspec.json.encode(payload).decode())

    def close(self) -> None:
        self.stop.set()
        self.thread.join()
        self.log("shutdown")


class PeerL1PromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self.metrics: dict[tuple[int, str], Any] = {}
        for definitions, cls, suffix in (
            (COUNTERS, self._counter_cls, "_total"),
            (GAUGES, self._gauge_cls, ""),
        ):
            for name, (documentation, vocabulary) in definitions.items():
                kwargs: dict[str, Any] = {}
                if not suffix:
                    kwargs["multiprocess_mode"] = "mostrecent"
                family = cls(
                    name=f"vllm:peer_l1_{name}{suffix}",
                    documentation=documentation,
                    labelnames=[*labelnames, *vocabulary],
                    **kwargs,
                )
                for values in product(*vocabulary.values()):
                    key = stat_key(name, dict(zip(vocabulary, values)), definitions)
                    for engine, engine_values in per_engine_labelvalues.items():
                        self.metrics[engine, key] = family.labels(
                            *engine_values, *values
                        )

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        for key, value in transfer_stats_data.get("counters", {}).items():
            self.metrics[engine_idx, key].inc(value)
        for key, value in transfer_stats_data.get("gauges", {}).items():
            self.metrics[engine_idx, key].set(value)
