# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AscendStore's worker-side lookup service for whole-block transfers."""

import hashlib
import threading

import msgspec
import zmq

from vllm import envs
from vllm.logger import init_logger

from .backend.mooncake_backend import MooncakeBackend

logger = init_logger(__name__)


def lookup_path(engine_id: str) -> str:
    name = hashlib.sha256(engine_id.encode()).hexdigest()[:16]
    return f"ipc://{envs.VLLM_RPC_BASE_PATH}/gpu_store_{name}"


class LookupKeyClient:
    def __init__(self, engine_id: str):
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, 1000)
        self.socket.setsockopt(zmq.SNDTIMEO, 1000)
        self.socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
        self.socket.connect(lookup_path(engine_id))

    def exists(self, keys: list[str]) -> list[int]:
        try:
            self.socket.send(msgspec.msgpack.encode(keys))
            return msgspec.msgpack.decode(self.socket.recv())
        except zmq.Again:
            logger.warning("GPUStore lookup timed out, treating as a miss")
            return []

    def close(self) -> None:
        self.socket.close(linger=0)


class LookupKeyServer:
    def __init__(self, engine_id: str, backend: MooncakeBackend):
        self.backend = backend
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.bind(lookup_path(engine_id))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            if not self.socket.poll(100):
                continue
            data = self.socket.recv()
            try:
                results = self.backend.exists(
                    msgspec.msgpack.decode(data, type=list[str])
                )
            except Exception:
                logger.exception("GPUStore lookup failed")
                results = []
            self.socket.send(msgspec.msgpack.encode(results))

    def close(self) -> None:
        self.stop.set()
        self.thread.join()
        self.socket.close(linger=0)
