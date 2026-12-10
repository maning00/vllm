# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a peer L1 placement relay with a fixed owner list."""

import argparse
import hashlib
import os
import signal
import threading

from .native import PlacementRelay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--shared-secret-env", required=True)
    parser.add_argument(
        "--owner",
        action="append",
        required=True,
        nargs=3,
        metavar=("ENDPOINT", "EPOCH", "PREFIX_LIMIT"),
    )
    args = parser.parse_args()
    secret = os.environ.get(args.shared_secret_env)
    if not secret:
        parser.error("--shared-secret-env must name a nonempty environment variable")
    owners = [
        (endpoint, int(epoch), int(limit)) for endpoint, epoch, limit in args.owner
    ]
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    relay = PlacementRelay(
        args.endpoint, owners, credential=hashlib.sha256(secret.encode()).digest()
    )
    try:
        print(f"session={relay.session}", flush=True)
        stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        relay.close()


if __name__ == "__main__":
    main()
