"""Authenticated TCP collection with fixed-layout arrays and no object deserialization."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import closing
from dataclasses import asdict
import hmac
import json
import multiprocessing as mp
from pathlib import Path
import secrets
import socket
from struct import Struct
import threading
from time import monotonic, sleep

import numpy as np
import torch

from ..env.backends.sts2_csharp import STS2BinaryConfig, STS2PipelinedVecEnv
from ..env.shm_ring import OBS_FIELDS, ROLLOUT_TOKEN, rollout_fields
from ..models.sts2_entity_transformer import STS2EntityTransformer, STS2ModelConfig
from .sts2_rollout import (ACTOR_GAE_OPTIONS, COOP_TOTALS_WIDTH, ActorSettings, CPUInference, COLLECT, INFER, RolloutActor,
                           rollout_advantages)

_MAGIC = b"OPENSTS-COLLECT-2\0"
_LENGTH = Struct("<I")
_PROGRESS = Struct("<d")
_COOP_COLLECT = 3  # Completion with co-op totals after the regular rollout arrays.
_COOP_TOTALS = Struct(f"<{COOP_TOTALS_WIDTH}d")
_INFERENCE_OUTPUTS = ("value", "action", "logp")


def read_token(path):
    token = Path(path).read_bytes().strip()
    if not 16 <= len(token) <= 4096:
        raise ValueError("The collector token must contain 16 to 4096 bytes")
    return token


def _read_into(connection, target):
    with memoryview(target).cast("B") as buffer:
        position = 0
        while position < len(buffer):
            count = connection.recv_into(buffer[position:])
            if not count:
                raise EOFError("STS2 collector connection closed")
            position += count


def _read(connection, length):
    payload = bytearray(length)
    _read_into(connection, payload)
    return payload


def _read_json(connection):
    length, = _LENGTH.unpack(_read(connection, _LENGTH.size))
    if length > 65536:
        raise ValueError("Oversized STS2 collector configuration")
    return json.loads(_read(connection, length))


def _send_json(connection, value):
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    connection.sendall(_LENGTH.pack(len(payload)) + payload)


def _arrays(model, count):
    return {key: np.empty((count, *shape), dtype=dtype) for key, (dtype, shape) in
            rollout_fields(model.max_tokens, model.max_actions).items()}


def _send_array(connection, array):
    with memoryview(array).cast("B") as payload:
        connection.sendall(payload)


def _valid_rows(rows, config, version):
    actions, legal = rows["action"], rows["cand_mask"]
    lanes = rows["lane_id"]
    if (not (rows["version"] == version).all() or (actions < 0).any() or (actions >= config.model.max_actions).any()
            or (lanes < 0).any() or (lanes >= config.envs_per_actor).any()
            or not legal[np.arange(len(actions)), actions].all()
            or not all(np.isfinite(rows[key]).all() for key in ("tok_feats", "cand_feats", "reward", "next_value",
                                                                "value", "logp"))):
        raise ValueError("Remote STS2 collector returned invalid transitions")


class RemoteGPUInference:
    def __init__(self, connection, rows):
        self.connection, self.rows = connection, rows

    def __call__(self, start, count, *, bootstrap=False):
        active = slice(start, start + count)
        self.connection.sendall(ROLLOUT_TOKEN.pack(INFER, count, int(bootstrap)))
        for field in OBS_FIELDS:
            _send_array(self.connection, self.rows[field][active])
        for field in _INFERENCE_OUTPUTS[:1] if bootstrap else _INFERENCE_OUTPUTS:
            _read_into(self.connection, self.rows[field][active])


class RemoteCollectorServer:
    def __init__(self, config, rank=0, *, remote_infer=None, content_table=None):
        self.config = config
        self.world = len(config.device_list)
        if not 0 <= rank < self.world:
            raise ValueError("Invalid STS2 collector rank")
        self.remote_inference = config.resolved_remote_inference(torch.device(config.device_list[rank]))
        self.remote_infer = remote_infer
        self.content_table = (content_table.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                              if content_table is not None and self.remote_inference == "cpu" else None)
        self.scratch = threading.local()
        self.capacity = config.remote_actors_per_rank
        self.token = read_token(config.remote_token_file)
        self.sessions = {}
        self.seats = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        first_remote = config.actors * self.world
        self.seat_range = range(first_remote + rank * self.capacity, first_remote + (rank + 1) * self.capacity)
        # Stride by world so reconnects cannot reuse another rank's seed identity.
        self.next_id = first_remote + rank
        self.listener = socket.create_server((config.remote_bind, config.remote_port + rank))
        self.listener.settimeout(0.25)
        self.executor = ThreadPoolExecutor(max_workers=self.capacity)
        self.thread = threading.Thread(target=self._accept, name="sts2-remote-listener", daemon=True)
        self.thread.start()

    def _accept(self):
        while not self.stop.is_set():
            try:
                connection, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self.lock:
                    full = len(self.sessions) >= self.capacity
                if full:
                    connection.close()
                    continue
                connection.settimeout(min(2, self.config.worker_timeout))
                challenge = secrets.token_bytes(32)
                connection.sendall(_MAGIC + challenge)
                digest = hmac.digest(self.token, challenge, "sha256")
                if not hmac.compare_digest(_read(connection, len(digest)), digest):
                    connection.close()
                    continue
                identity = self.next_id
                self.next_id += self.world
                with self.lock:
                    seat = min(set(self.seat_range).difference(self.seats.values()))
                settings = self.config.actor_settings(identity, pool_slot=seat)
                actor_config = asdict(settings)
                if not settings.adaptive_curriculum:
                    # Keep the default handshake usable by existing collectors.
                    del actor_config["adaptive_curriculum"]
                for option in ACTOR_GAE_OPTIONS:
                    enabled = settings.two_clock_gae if option == "macro_lam" else actor_config[option]
                    if self.remote_inference == "cpu" or not enabled:
                        del actor_config[option]
                capacity = self.config.batch_steps // self.world
                model_config = asdict(self.config.model)
                binary_config = asdict(self.config.actor_binary)
                if not model_config["obs_coop"]:
                    del model_config["obs_coop"]
                if binary_config["players"] == 1:
                    del binary_config["players"]
                content = ({"content_width": self.content_table.shape[1]} if self.content_table is not None else {})
                connection.sendall(hmac.digest(self.token, b"learner:" + challenge, "sha256"))
                _send_json(connection, {"model": model_config, "binary": binary_config, "actor": actor_config,
                                        "capacity": capacity, **content,
                                        "remote_inference": self.remote_inference, "gamma": self.config.gamma,
                                        "gae_lambda": self.config.gae_lambda})
                connection.settimeout(self.config.worker_timeout)
                if self.content_table is not None:
                    _send_array(connection, self.content_table)
                with self.lock:
                    self.sessions[identity] = connection
                    self.seats[identity] = seat
            except (OSError, EOFError, ValueError):
                connection.close()

    def _request(self, identity, connection, weights, version, count, *, worker_slot=None):
        try:
            connection.sendall(ROLLOUT_TOKEN.pack(COLLECT, count, version))
            if worker_slot is None:
                for array in weights:
                    _send_array(connection, array)
            while True:
                operation, size, metadata = ROLLOUT_TOKEN.unpack(_read(connection, ROLLOUT_TOKEN.size))
                if operation != INFER or worker_slot is None:
                    break
                if not 0 < size <= self.config.envs_per_actor or metadata not in (0, 1) or self.remote_infer is None:
                    raise ValueError("Invalid remote STS2 inference request")
                bootstrap = bool(metadata)
                if not hasattr(self.scratch, "rows"):
                    self.scratch.rows = _arrays(self.config.model, self.config.envs_per_actor)
                scratch = self.scratch.rows
                for field in OBS_FIELDS:
                    _read_into(connection, scratch[field][:size])
                self.remote_infer(worker_slot, scratch, 0, size, bootstrap)
                for field in _INFERENCE_OUTPUTS[:1] if bootstrap else _INFERENCE_OUTPUTS:
                    _send_array(connection, scratch[field][:size])
            if operation not in (COLLECT, _COOP_COLLECT) or size != count or metadata >> 32 != version:
                raise ValueError("Remote STS2 rollout size or version did not match")
            rows = _arrays(self.config.model, count)
            for array in rows.values():
                _read_into(connection, array)
            if self.config.adaptive_curriculum:
                progress, = _PROGRESS.unpack(_read(connection, _PROGRESS.size))
                if not 0 <= progress <= 1:
                    raise ValueError("Invalid remote STS2 curriculum progress")
                rows["_curriculum_progress"] = progress
            if operation == _COOP_COLLECT:
                coop_totals = _COOP_TOTALS.unpack(_read(connection, _COOP_TOTALS.size))
                if not (1 <= coop_totals[0] <= count and np.isfinite(coop_totals).all()):
                    raise ValueError("Invalid remote STS2 co-op totals")
                rows["_coop_totals"] = coop_totals
            _valid_rows(rows, self.config, version)
            if worker_slot is not None and not all(np.isfinite(rows[key]).all() for key in ("advantage", "returns")):
                raise ValueError("Remote STS2 collector returned non-finite GAE")
            return rows, count, self.config.envs_per_actor, metadata & 0xFFFF_FFFF
        except (OSError, EOFError, ValueError):
            self._drop(identity, connection)
            return None

    def _drop(self, identity, connection):
        with self.lock:
            self.sessions.pop(identity, None)
            self.seats.pop(identity, None)
        try:
            connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        connection.close()

    def submit(self, model, version, count):
        gpu = self.remote_inference == "gpu"
        with self.lock:
            sessions = [(identity, connection, self.seats[identity] - self.seat_range.start if gpu else None)
                        for identity, connection in list(self.sessions.items())[:count]]
        if not sessions:
            return ()
        weights = () if gpu else [tensor.detach().cpu().contiguous().numpy() for tensor in model.state_dict().values()]
        # One equal share per online remote actor and local actor.
        width, extra = divmod(count, len(sessions) + self.config.actors)
        assignments = []
        for index, (identity, connection, worker_slot) in enumerate(sessions):
            size = width + (index < extra)
            if size:
                future = self.executor.submit(self._request, identity, connection, weights, version, size,
                                              worker_slot=worker_slot)
                assignments.append(((future, identity, connection), size))
        return assignments

    def results(self, assignments):
        rollouts, missing = [], 0
        deadline = monotonic() + self.config.worker_timeout
        for (future, identity, connection), size in assignments:
            try:
                result = future.result(timeout=max(0, deadline - monotonic()))
            except FutureTimeout:
                self._drop(identity, connection)
                if self.remote_inference == "gpu":
                    # Drain any in-flight inference before the learner can update the policy.
                    future.result()
                result = None
            if result is None:
                missing += size
            else:
                rollouts.append(result)
        return rollouts, missing

    def close(self):
        self.stop.set()
        self.listener.close()
        self.thread.join()
        with self.lock:
            sessions = list(self.sessions.items())
        for identity, connection in sessions:
            self._drop(identity, connection)
        self.executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _collector_worker(host, port, token_path, runtime, lanes, connect_timeout):
    torch.set_num_threads(1)
    token = read_token(token_path)
    deadline = monotonic() + connect_timeout
    while True:
        try:
            connection = socket.create_connection((host, port), timeout=min(2, connect_timeout))
            break
        except OSError:
            if monotonic() >= deadline:
                raise
            sleep(min(0.25, max(0, deadline - monotonic())))
    with closing(connection):
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _collector_session(connection, token, runtime, lanes)


def _collector_session(connection, token, runtime, lanes):
    if _read(connection, len(_MAGIC)) != _MAGIC:
        raise ValueError("Unsupported STS2 collector protocol")
    challenge = _read(connection, 32)
    connection.sendall(hmac.digest(token, challenge, "sha256"))
    proof = hmac.digest(token, b"learner:" + challenge, "sha256")
    if not hmac.compare_digest(_read(connection, len(proof)), proof):
        raise ValueError("STS2 collector could not authenticate the learner")
    handshake = _read_json(connection)
    config = STS2ModelConfig(**handshake["model"])
    binary = STS2BinaryConfig(**handshake["binary"])
    settings = ActorSettings(**handshake["actor"])
    capacity = handshake["capacity"]
    inference = handshake.get("remote_inference", "cpu")
    if inference not in ("cpu", "gpu"):
        raise ValueError("Invalid remote STS2 inference mode")
    if lanes is not None and lanes != settings.envs:
        raise ValueError("Collector --envs-per-actor must match learner --envs-per-actor")
    if type(capacity) is not int or not 0 < capacity <= 1_048_576:
        raise ValueError("Invalid remote STS2 rollout capacity")
    connection.settimeout(None)
    rows = _arrays(config, capacity + settings.envs)
    weights = ()
    if inference == "gpu":
        policy = RemoteGPUInference(connection, rows)
    else:
        content_table = None
        if (width := handshake.get("content_width")) is not None:
            if type(width) is not int or width < 1:
                raise ValueError("Invalid remote STS2 content table width")
            features = np.empty((config.vocab_size, width), dtype=np.float32)
            _read_into(connection, features)
            content_table = torch.from_numpy(features)
        model = STS2EntityTransformer(config, content_table=content_table)
        weights = [tensor.detach().numpy() for tensor in model.state_dict().values()]
        policy = CPUInference(model, rows, settings.action_seed)
    with STS2PipelinedVecEnv(runtime, binary, settings.envs) as env:
        actor = RolloutActor(env, rows, config, settings, policy)
        while True:
            try:
                operation, count, version = ROLLOUT_TOKEN.unpack(_read(connection, ROLLOUT_TOKEN.size))
            except EOFError:
                return
            if operation != COLLECT or not 0 < count <= capacity:
                raise ValueError("Invalid remote STS2 collection request")
            for array in weights:
                _read_into(connection, array)
            pool_size = actor.collect(count, version)
            if inference == "gpu":
                rollout_advantages(rows, count, settings.envs, settings)
            else:
                rows["advantage"][:count].fill(0)
                rows["returns"][:count].fill(0)
            completion = COLLECT if actor.coop_totals is None else _COOP_COLLECT
            connection.sendall(ROLLOUT_TOKEN.pack(completion, count, (version << 32) | pool_size))
            for array in rows.values():
                _send_array(connection, array[:count])
            if settings.adaptive_curriculum:
                connection.sendall(_PROGRESS.pack(actor.curriculum.progress))
            if actor.coop_totals is not None:
                connection.sendall(_COOP_TOTALS.pack(*actor.coop_totals))


def run_collector(host, port, token_path, runtime, actors=1, lanes=None, connect_timeout=15.0, world_size=1):
    if (world_size < 1 or not 0 < port <= 65536 - world_size or actors < 1
            or lanes is not None and lanes < 1 or not 0 < connect_timeout <= 600):
        raise ValueError("Invalid STS2 collector port range, world size, actor count, or timeout")
    args = [(host, port + index % world_size, token_path, runtime, lanes, connect_timeout)
            for index in range(actors)]
    if actors == 1:
        _collector_worker(*args[0])
        return
    with mp.get_context("spawn").Pool(actors) as pool:
        pool.starmap(_collector_worker, args)
