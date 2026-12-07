"""Bounded, little-endian version 1 observation frames."""

import struct
from typing import BinaryIO

import numpy as np

from .types import Observation

_LENGTH = struct.Struct("<I")
_HEADER = struct.Struct("<HHQ6H")
ERROR_PREFIX = 0xFFFFFFFF
MAX_PAYLOAD = 16 * 1024 * 1024
SCHEMA_VERSION = 1


class ProtocolError(ValueError):
    """Malformed, unsupported, or incomplete frame."""


class RemoteError(ProtocolError):
    """The host sent an explicit error frame."""


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise ProtocolError("Unexpected end of observation stream")
        data.extend(chunk)
    return bytes(data)


def _check_size(size: int) -> None:
    if size > MAX_PAYLOAD:
        raise ProtocolError("Observation frame exceeds the 16 MiB limit")


def encode_error(message: str) -> bytes:
    payload = message.encode("utf-8")
    _check_size(len(payload))
    return _LENGTH.pack(ERROR_PREFIX) + _LENGTH.pack(len(payload)) + payload


def encode_observation(obs: Observation) -> bytes:
    if obs.schema_version != SCHEMA_VERSION or not 0 <= obs.step_id < 2**64:
        raise ProtocolError("Unsupported schema version or decision ID")
    if obs.entities.ndim != 2 or obs.candidates.ndim != 2 or obs.context.ndim != 1:
        raise ProtocolError("Expected entity and candidate matrices and a context vector")
    if obs.private is not None and (obs.private.ndim != 1 or not obs.private.size):
        raise ProtocolError("Private features must be a nonempty vector when present")
    rows, width = obs.entities.shape
    count, features = obs.candidates.shape
    if obs.legal_mask.shape != (count,) or obs.legal_mask.dtype != np.bool_:
        raise ProtocolError("Legal mask must be a boolean vector matching the candidate count")
    private_size = 0 if obs.private is None else obs.private.size
    dims = (rows, width, count, features, obs.context.size, private_size)
    if any(n > 65535 for n in dims) or not width or not features:
        raise ProtocolError("Unsupported observation dimensions")
    _check_size(_HEADER.size + 4 * (rows * width + count * features + obs.context.size + private_size) + count)
    flags = int(obs.macro_mask) | (2 if obs.private is not None else 0)
    arrays = (obs.entities, obs.candidates, obs.context, obs.private)
    payload = _HEADER.pack(SCHEMA_VERSION, flags, obs.step_id, *dims)
    payload += b"".join(np.asarray(array, dtype="<f4").tobytes() for array in arrays if array is not None)
    payload += obs.legal_mask.tobytes()
    return _LENGTH.pack(len(payload)) + payload


def _decode_payload(payload: bytes) -> Observation:
    if len(payload) < _HEADER.size:
        raise ProtocolError("Observation header is incomplete")
    version, flags, step, rows, width, count, features, context, private = _HEADER.unpack_from(payload)
    if version != SCHEMA_VERSION or flags & ~3 or bool(flags & 2) != bool(private):
        raise ProtocolError("Unsupported schema or inconsistent observation flags")
    if not width or not features:
        raise ProtocolError("Entity and candidate feature widths must be positive")
    floats = rows * width + count * features + context + private
    if len(payload) != _HEADER.size + 4 * floats + count:
        raise ProtocolError("Observation dimensions do not match frame length")
    mask = np.frombuffer(payload, dtype=np.uint8, count=count, offset=_HEADER.size + 4 * floats)
    if (mask > 1).any():
        raise ProtocolError("Legal mask bytes must be 0 or 1")
    data = np.frombuffer(payload, dtype="<f4", count=floats, offset=_HEADER.size).astype(np.float32, copy=False)
    entities, candidates, ctx, hidden = np.split(data, [rows * width, rows * width + count * features, floats - private])
    return Observation(entities.reshape(rows, width), candidates.reshape(count, features),
                       mask.view(np.bool_), ctx, hidden if private else None, version, bool(flags & 1), step)


def _decode_error(payload: bytes) -> str:
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProtocolError("Error frame is not valid UTF-8") from error


def read_observation(stream: BinaryIO) -> Observation:
    """Read exactly one frame, leaving the next frame in the stream."""
    size, = _LENGTH.unpack(_read_exact(stream, _LENGTH.size))
    if size == ERROR_PREFIX:
        size, = _LENGTH.unpack(_read_exact(stream, _LENGTH.size))
        _check_size(size)
        raise RemoteError(_decode_error(_read_exact(stream, size)))
    _check_size(size)
    return _decode_payload(_read_exact(stream, size))


def decode_observation(frame: bytes) -> Observation:
    """Decode one complete frame and reject trailing data."""
    from io import BytesIO

    stream = BytesIO(frame)
    try:
        observation = read_observation(stream)
    except RemoteError:
        if stream.read(1):
            raise ProtocolError("Trailing bytes after error frame") from None
        raise
    if stream.read(1):
        raise ProtocolError("Trailing bytes after observation frame")
    return observation
