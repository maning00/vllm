# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP>1 engines pair each TP rank with the same rank of an equal-TP owner."""

from concurrent.futures import Future
from dataclasses import replace

import pytest

from tests.v1.kv_connector.unit.peer_l1_utils import (
    async_scheduler as async_scheduler,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    clock as clock,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    scheduler_resources as scheduler_resources,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    tcp_members as tcp_members,
)
from tests.v1.kv_connector.unit.peer_l1_utils import (
    wait_until,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.async_load import (
    AsyncReceives,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerHandshake,
    PeerMemory,
    TensorGeometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import Grant

pytestmark = pytest.mark.cpu_test


def _member(epoch: int, rdma: bytes) -> PeerMemory:
    return PeerMemory(
        0,
        "tcp://127.0.0.1:28500",
        epoch,
        "host",
        0,
        "geometry",
        128,
        ((TensorGeometry((0,), 0, 128, 1, (1, 1, 1), 1),),),
        {},
        backing_bytes=128,
        instance_id="owner",
        kv_compatibility_id="weights",
        hash_settings="sha256-seed-fixed",
        restart_group="owner",
        session_kinds=("rdma",),
        rdma=rdma,
        rdma_transport="mori",
    )


def test_tp_handshakes_merge_registrations_and_pair_equal_tp_sizes():
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.registry import (
        compatible,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
        merge_tp_handshakes,
    )

    secret = b"s" * 32
    merged = merge_tp_handshakes(
        [
            PeerHandshake([_member(7, b"rank 0")], secret),
            PeerHandshake([_member(8, b"rank 1")], secret),
        ]
    )
    (owner,) = merged.members
    assert merged.credential == secret
    assert (owner.epoch, owner.rdma) == (7, b"rank 0")
    assert owner.tp_rdma == (b"rank 0", b"rank 1")

    reader = replace(owner, instance_id="reader", restart_group="reader")
    assert compatible(reader, owner)
    assert not compatible(replace(reader, tp_rdma=()), owner)
    assert not compatible(replace(reader, tp_rdma=(b"a",) * 4), owner)

    with pytest.raises(ValueError, match="KV geometry"):
        merge_tp_handshakes(
            [
                PeerHandshake([_member(7, b"rank 0")], secret),
                PeerHandshake([replace(_member(8, b"rank 1"), num_blocks=64)], secret),
            ]
        )
    with pytest.raises(ValueError, match="single DP rank"):
        merge_tp_handshakes(
            [
                PeerHandshake([_member(7, b"rank 0"), _member(9, b"other")], secret),
                PeerHandshake([_member(8, b"rank 1")], secret),
            ]
        )


def test_rdma_session_opens_the_owner_registration_of_its_tp_rank():
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.rdma import (
        RdmaReadMover,
    )

    opened: list[bytes] = []

    class Transport:
        name = "mori"
        max_ranges_per_post = 4
        max_range_bytes = max_bytes_per_post = max_outstanding_bytes = 1 << 20
        max_outstanding_posts = 2

        def open(self, advertisement: bytes) -> object:
            opened.append(advertisement)
            return object()

    mover = object.__new__(RdmaReadMover)
    mover.transport, mover.local = Transport(), _member(9, b"reader")
    mover.domain = SimpleNamespace(credential=b"c" * 32)
    owner = replace(_member(7, b"rank 0"), tp_rdma=(b"rank 0", b"rank 1"))
    for tp_rank, remote, expected in (
        (1, owner, b"rank 1"),
        (0, owner, b"rank 0"),
        (0, replace(owner, tp_rdma=()), b"rank 0"),
    ):
        mover.tp_rank, mover._sessions = tp_rank, {}
        mover._session(remote)
        assert opened[-1] == expected


@pytest.mark.parametrize("scheduler_resources", [{"mtp": True}], indirect=True)
def test_tp_ranks_release_grant_and_quarantine_after_every_rank_drains(
    async_scheduler,
):
    from vllm.v1.outputs import KVConnectorOutput

    scheduler, _, scheduled, remote, _ = async_scheduler(
        remote_tokens=1280, prompt_tokens=1280, num_blocks=128
    )
    policy = scheduler.connector._scheduler
    policy.tp_size = 2
    (job,) = scheduled.kv_connector_metadata.jobs
    assert job.grant.lease_s is not None
    released: list[Grant] = []
    ranks = [AsyncReceives(released.append, defer_release=True) for _ in range(2)]
    reads = [rank.add(job, 1.0) for rank in ranks]
    late: Future[bool] = Future()
    for read in reads:
        assert read.begin()
    # Rank 0's DMA may still land; rank 1's read completed and drained.
    reads[0].complete(False, drained=False, drain_query=late.done)
    reads[1].complete(True, drained=True)

    def step():
        results = [rank.poll() for rank in ranks]
        meta = ranks[0].metadata(1).aggregate(ranks[1].metadata(1))
        scheduler.connector.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=meta)
        )
        return results, meta

    results, meta = step()
    assert [r.finished_recving for r in results] == [{job.request_id}] * 2
    assert results[0].failed_recving == {job.request_id}
    assert meta.drained_grants[reads[0].identity][1] == 1
    assert not released
    targets = {target for _, _, target in job.blocks}
    assert policy._quarantine_rows == len(targets)
    assert remote.refs > 0

    late.set_result(True)
    _, meta = step()
    assert meta.drained_grants[reads[0].identity][1] == 1
    assert not released
    assert policy._quarantine_rows == 0
    assert not policy._drained_grants
    wait_until(lambda: remote.refs == 0)


def test_tp_workers_report_their_watermark_every_step():
    from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
        CompletionWatermark,
        PeerWorker,
    )

    worker = object.__new__(PeerWorker)
    worker._watermark, worker._completed_step = CompletionWatermark(), 0
    worker._receives = AsyncReceives(lambda grant: None, defer_release=True)
    worker.tp_size = 2
    worker._watermark.record(3, lambda: True)
    first, second = worker.report(), worker.report()
    assert first is not None and second is not None
    assert first.completed_step == second.completed_step == 3
    worker.tp_size = 1
    assert worker.report() is None
