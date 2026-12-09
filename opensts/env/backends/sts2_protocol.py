"""Compact STS2 wire frames and the fixed-width policy input layout."""

from dataclasses import dataclass, field
import json
from struct import unpack_from
from typing import Any

import numpy as np

HEADER_DIM = 34
TOK_INTS, TOK_FEATS, TOK_PRIV = 5, 20, 2
CAND_INTS, CAND_FEATS = 5, 12
TOKEN_VOCAB_COLUMN = 1
CANDIDATE_VOCAB_COLUMN = 3


class STS2HostError(RuntimeError):
    """The host rejected a request or sent an invalid response."""


@dataclass(slots=True)
class STS2Frame:
    header: np.ndarray
    tok_ints: np.ndarray
    tok_feats: np.ndarray
    tok_priv: np.ndarray
    cand_ints: np.ndarray
    cand_feats: np.ndarray
    labels: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def decision_kind(self) -> int:
        return int(self.header[1])

    @property
    def num_actions(self) -> int:
        return int(self.header[3])

    @property
    def done(self) -> bool:
        return bool(self.header[4])

    @property
    def victory(self) -> bool:
        return bool(self.header[5])

    @property
    def act(self) -> int:
        return int(self.header[6])

    @property
    def floor(self) -> int:
        return int(self.header[7])

    @property
    def hp(self) -> int:
        return int(self.header[8])

    @property
    def max_hp(self) -> int:
        return int(self.header[9])

    @property
    def gold(self) -> int:
        return int(self.header[10])

    @property
    def in_combat(self) -> bool:
        return bool(self.header[11])

    @property
    def combats_won(self) -> int:
        return int(self.header[12])

    @property
    def steps(self) -> int:
        return int(self.header[13])

    @property
    def stuck(self) -> bool:
        return bool(self.header[15])


def parse_sts2_frame(buf: bytes | bytearray) -> STS2Frame:
    """Borrow numeric columns from the payload, allocating only for legacy padding."""
    if buf.startswith(b"\xff\xff\xff\xff"):
        raise STS2HostError(buf[4:].decode("utf-8", "replace"))
    if len(buf) < 4:
        raise STS2HostError("Truncated STS2 frame version")
    version, = unpack_from("<i", buf)
    if not 12 <= version <= 23:
        raise STS2HostError(f"Unsupported STS2 frame version {version}")
    nh = 34 if version >= 19 else {14: 24, 15: 26, 16: 28, 17: 30, 18: 32}.get(version, 18)
    if len(buf) < 4 * nh:
        raise STS2HostError("Truncated STS2 frame header")
    header = np.frombuffer(buf, dtype="<i4", count=nh)
    if nh < HEADER_DIM:
        header = np.pad(header, (0, HEADER_DIM - nh))
    n, m = map(int, header[2:4])
    cand_width = 8 if version <= 18 else CAND_FEATS
    if min(n, m) < 0 or len(buf) < 4 * (nh + n * (TOK_INTS + TOK_FEATS + TOK_PRIV) + m * (CAND_INTS + cand_width)):
        raise STS2HostError("Invalid STS2 frame dimensions")
    offset = 4 * nh

    def column(rows, width, dtype):
        nonlocal offset
        result = np.frombuffer(buf, dtype=dtype, count=rows * width, offset=offset).reshape(rows, width)
        offset += 4 * rows * width
        return result

    tok_ints = column(n, TOK_INTS, "<i4")
    tok_feats = column(n, TOK_FEATS, "<f4")
    tok_priv = column(n, TOK_PRIV, "<f4")
    cand_ints = column(m, CAND_INTS, "<i4")
    cand_feats = column(m, cand_width, "<f4")
    if cand_width < CAND_FEATS:
        cand_feats = np.pad(cand_feats, ((0, 0), (0, CAND_FEATS - cand_width)))

    def trailer(default):
        nonlocal offset
        if offset == len(buf):
            return default
        if len(buf) - offset < 4:
            raise STS2HostError("Truncated STS2 frame trailer length")
        size, = unpack_from("<i", buf, offset)
        offset += 4
        if not 0 <= size <= len(buf) - offset:
            raise STS2HostError("Invalid STS2 frame trailer length")
        start, offset = offset, offset + size
        try:
            return json.loads(buf[start:offset]) if size else default
        except (UnicodeError, ValueError) as exc:
            raise STS2HostError("Invalid JSON in STS2 frame trailer") from exc

    labels, extra = trailer(None), trailer({})
    if offset != len(buf) or not isinstance(extra, dict):
        raise STS2HostError("Invalid STS2 frame extra metadata")
    return STS2Frame(header, tok_ints, tok_feats, tok_priv, cand_ints, cand_feats, labels, extra)


def pack_frame_into(frame, dst_header, dst_tok_ints, dst_tok_feats, dst_tok_mask,
                    dst_cand_ints, dst_cand_feats, dst_cand_mask, max_tokens=192,
                    max_actions=48, *, vocab_size=4096):
    """Copy into the caller's storage and clear all reused padding in place."""
    if min(max_tokens, max_actions, vocab_size) < 1:
        raise ValueError("STS2 policy dimensions must be positive")
    n = min(len(frame.tok_ints), max_tokens)
    m = min(len(frame.cand_ints), max_actions)
    header = dst_header.reshape(HEADER_DIM)
    header[:] = frame.header
    header[2:4] = n, m
    for dst, src, capacity, used in (
        (dst_tok_ints, frame.tok_ints, max_tokens, n), (dst_tok_feats, frame.tok_feats, max_tokens, n),
        (dst_cand_ints, frame.cand_ints, max_actions, m), (dst_cand_feats, frame.cand_feats, max_actions, m),
    ):
        target = dst.reshape(capacity, src.shape[1])
        target[:used] = src[:used]
        target[used:] = 0
    for dst, capacity, used in ((dst_tok_mask, max_tokens, n), (dst_cand_mask, max_actions, m)):
        mask = dst.reshape(capacity)
        mask[:used] = True
        mask[used:] = False
    tokens = dst_tok_ints.reshape(max_tokens, TOK_INTS)[:n, TOKEN_VOCAB_COLUMN]
    candidates = dst_cand_ints.reshape(max_actions, CAND_INTS)[:m, CANDIDATE_VOCAB_COLUMN]
    np.clip(tokens, 0, vocab_size - 1, out=tokens)
    np.clip(candidates, 0, vocab_size - 1, out=candidates)
