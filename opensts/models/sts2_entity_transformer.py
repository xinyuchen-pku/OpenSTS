"""Fixed-size policy for compact STS2 entity and action tables."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..env.backends.sts2_protocol import CANDIDATE_VOCAB_COLUMN, TOKEN_VOCAB_COLUMN


@dataclass(frozen=True, slots=True)
class STS2ModelConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ff_mult: int = 2
    max_tokens: int = 192
    max_actions: int = 48
    header_dim: int = 34
    tok_feats: int = 20
    cand_feats: int = 12
    value_bins: int = 0
    value_min: float = -5.0
    value_max: float = 5.0
    value_sigma: float = 0.1
    n_kinds: int = 16
    n_zones: int = 19
    n_actions: int = 32
    n_decisions: int = 16
    n_modes: int = 4
    dual_value_heads: bool = False
    macro_attend: bool = False
    future_head: bool = False
    fh_dims: int = 5
    fh_detach: bool = False
    obs_v16: bool = False
    obs_v17: bool = False
    obs_v18: bool = False
    obs_v19: bool = False
    future_content: bool = False
    obs_coop: bool = False

    @classmethod
    def reproduction(cls, **overrides):
        """Enable the reference model features with the compact observation interface."""
        options = dict(max_actions=32, dual_value_heads=True, macro_attend=True, future_head=True,
                       obs_v16=True, obs_v17=True, obs_v18=True, obs_v19=True, future_content=True)
        return cls(**(options | overrides))

    @property
    def reference_features(self) -> bool:
        return (self.dual_value_heads or self.macro_attend or self.future_content
                or self.obs_v16 or self.obs_v17 or self.obs_v18 or self.obs_v19)

    def __post_init__(self):
        dimensions = (self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.ff_mult,
                      self.max_tokens, self.max_actions, self.n_kinds, self.n_zones,
                      self.n_actions, self.n_decisions, self.n_modes, self.fh_dims)
        if any(type(value) is not int or value < 1 for value in dimensions) or self.d_model % self.n_heads:
            raise ValueError("Invalid STS2 model dimensions or attention head count")
        if (self.header_dim, self.tok_feats, self.cand_feats) != (34, 20, 12):
            raise ValueError("STS2 model input widths must match the compact frame layout")
        if self.future_head and self.d_model < 2:
            raise ValueError("The future head needs a model width of at least two")
        if (type(self.value_bins) is not int or self.value_bins < 0 or self.value_bins == 1
                or not -float("inf") < self.value_min < self.value_max < float("inf")
                or not 0 < self.value_sigma < float("inf")):
            raise ValueError("Invalid STS2 value distribution")


class STS2ModelOutput(NamedTuple):
    logits: Tensor
    value: Tensor
    value_logits: Tensor | None = None
    value_macro: Tensor | None = None
    fh_pred: Tensor | None = None


STS2PolicyOutput = STS2ModelOutput


class _EncodedObservation(NamedTuple):
    records: Tensor
    context: Tensor
    core: Tensor
    mask: Tensor
    pooled: Tensor
    references: Tensor
    valid_references: Tensor
    ids: Tensor
    kinds: Tensor
    draw_mask: Tensor
    legacy_context: Tensor | None = None
    legacy_mask: Tensor | None = None
    is_2p: Tensor | None = None


def _native_sdpa(q: Tensor, k: Tensor, v: Tensor, padded_mask: Tensor) -> Tensor:
    # Keep the mask's row stride aligned and leave the head dimension unchanged.
    bias = torch.zeros_like(padded_mask, dtype=q.dtype).masked_fill(~padded_mask, -torch.inf)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None, None, :k.shape[-2]])


def _pad_attention_mask(mask: Tensor) -> Tensor:
    return F.pad(mask, (0, (-mask.shape[-1]) % 8))


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def _squash(values: Tensor) -> Tensor:
    return values.sign() * values.abs().clamp_max(1e4).log1p()


def load_content_table_file(path: str | Path) -> tuple[Tensor, list[str] | None]:
    """Load vocabulary features and their optional column names from a local file."""
    payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    table = payload.get("table") if isinstance(payload, Mapping) else payload
    names = payload.get("names") if isinstance(payload, Mapping) else None
    if not isinstance(table, Tensor) or table.ndim != 2 or not all(table.shape):
        raise ValueError("The STS2 content table must be a nonempty two-dimensional tensor")
    if names is not None and not _valid_content_names(names, table.shape[1]):
        raise ValueError("The STS2 content table must have one unique name per feature column")
    return table.detach().float().contiguous(), names


def _valid_content_names(names, width):
    return (isinstance(names, (list, tuple)) and len(names) == width
            and all(isinstance(name, str) for name in names) and len(set(names)) == width)


_PRETRAINED_HEADS = {"dec_emb": "decision_emb", "cand_mlp_m": "cand_mlp_macro",
                     "value_mlp_m": "value_mlp_macro", "kind_x": "kind_ext"}
_PRETRAINED_BLOCK = {"norm1": "norm", "self_attn.in_proj_weight": "qkv.weight",
                     "self_attn.in_proj_bias": "qkv.bias", "self_attn.out_proj": "out",
                     "norm2": "ff_norm", "linear1": "ff_in", "linear2": "ff_out"}


def _pretrained_key(name):
    name = name.removeprefix("module.")
    if name.startswith("encoder.layers."):
        layer, _, suffix = name.removeprefix("encoder.layers.").partition(".")
        for source, target in _PRETRAINED_BLOCK.items():
            if suffix == source or suffix.startswith(source + "."):
                return f"entity_body.{layer}.{target}{suffix[len(source):]}"
    head, separator, suffix = name.partition(".")
    return _PRETRAINED_HEADS.get(head, head) + separator + suffix


def load_pretrained_weights(model, checkpoint_path, *, content_names=None):
    """Initialize matching tensors from a trusted local checkpoint, preferring EMA weights."""
    checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("An STS2 pretrained checkpoint must be a dictionary")
    for key in ("ema", "ema_state", "model", "state", "raw"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, Mapping):
            source = candidate.get("shadow", candidate) if key in ("ema", "ema_state") else candidate
            if isinstance(source, Mapping) and any(isinstance(value, Tensor) for value in source.values()):
                break
    else:
        raise ValueError("The STS2 pretrained checkpoint has no model weights")

    target = model.state_dict()
    matched, extra = {}, []
    saved_names = checkpoint.get("content_names")
    for name, weight in source.items():
        if not isinstance(weight, Tensor):
            continue
        mapped = _pretrained_key(name)
        expected = target.get(mapped)
        if expected is not None and mapped == "content_proj.weight" and saved_names is not None and content_names is not None:
            if (weight.ndim != 2 or not _valid_content_names(saved_names, weight.shape[1])
                    or not _valid_content_names(content_names, expected.shape[1])):
                raise ValueError("Invalid feature column names for STS2 content projection")
            columns = {name: index for index, name in enumerate(saved_names)}
            aligned = weight.new_zeros((weight.shape[0], expected.shape[1]))
            for destination, column in enumerate(content_names):
                if column in columns:
                    aligned[:, destination] = weight[:, columns[column]]
            weight = aligned
        if expected is not None and weight.shape == expected.shape:
            matched[mapped] = weight
        elif expected is None or not mapped.startswith("coop_"):
            extra.append(name)

    result = model.load_state_dict(matched, strict=False)
    if "macro_attention.out.weight" not in matched and hasattr(model, "macro_attention"):
        nn.init.zeros_(model.macro_attention.out.weight)
        nn.init.zeros_(model.macro_attention.out.bias)
    return {"mapped": len(matched), "total": sum(isinstance(value, Tensor) for value in source.values()),
            "missing": result.missing_keys, "extra": extra}


def _zero_linear(input_width: int, output_width: int, *, bias: bool = False) -> nn.Linear:
    layer = nn.Linear(input_width, output_width, bias=bias)
    nn.init.zeros_(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


def _zero_embedding(entries: int, width: int) -> nn.Embedding:
    return nn.Embedding(entries, width, _weight=torch.zeros(entries, width))


def _score_head(input_width: int, hidden_width: int, output_width: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_width, hidden_width), nn.GELU(), nn.Linear(hidden_width, output_width))


# Integer codes in the compact observation.
GLOBAL, CREATURE, POWER, CARD, RELIC, ORB, MAP_NODE, OPTION = 1, 2, 3, 4, 5, 7, 8, 9
MOVE, BOARD_CELL, ROUTE_SUMMARY, COMBAT_STAT, ENCOUNTER_POOL, FUTURE_CONTENT, BOSS_REF, ORACLE = (
    10, 11, 14, 15, 16, 17, 18, 20
)
ALLY, HAND, DRAW, DISCARD, EXHAUST, DECK = 1, 3, 4, 5, 6, 7
BUY, SELECT_CELL = 14, 18
N_POOLS, FUTURE_SLOTS = 5, 3 * 5 * 8 * 2


def _teammate_features(kind, zone, tok_feats, tok_mask):
    hp, max_hp, block, alive = tok_feats[..., :4].unbind(-1)
    ally_mask = _player_rows(kind, zone, tok_feats, tok_mask) & (tok_feats[..., 15] > 0.5)
    max_hp = max_hp.clamp_min(1)
    energy, max_energy, p1_ready, gold = tok_feats[..., 6:10].unbind(-1)
    features = torch.stack(((hp / max_hp).clamp(0, 1), (block / max_hp).clamp(0, 10), alive.clamp(0, 1),
                            (energy / 5).clamp(0, 10), (max_energy / 5).clamp(0, 10), p1_ready.clamp(0, 1),
                            (gold / 300).clamp(0, 10), tok_feats[..., 12].clamp(0, 1)), dim=-1)
    features = torch.nan_to_num(features)
    features = features.masked_fill(~ally_mask[..., None], 0)
    return features, _masked_mean(features, ally_mask)


def _player_rows(kind, zone, raw, tok_mask):
    return tok_mask & (kind == CREATURE) & (zone == ALLY) & (raw[..., 5] > 0.5)


def _token_player_slots(kind, zone, owner, raw, tok_mask):
    players = _player_rows(kind, zone, raw, tok_mask)
    p0 = players & (raw[..., 15] <= 0.5)
    p1 = players & (raw[..., 15] > 0.5)
    is_2p = p1.any(1)
    p0_idx = p0.float().argmax(1)
    p1_idx = p1.float().argmax(1)
    owned = owner >= 0
    p1_token = is_2p[:, None] & tok_mask & (p1 | (owned & (owner == p1_idx[:, None])))
    p0_token = (is_2p[:, None] & p0.any(1)[:, None] & tok_mask & ~p1_token
                & (p0 | (owned & (owner == p0_idx[:, None]))))
    return torch.where(p1_token, 2, torch.where(p0_token, 1, 0)), is_2p


class EntityAttentionBlock(nn.Module):
    def __init__(self, config: STS2ModelConfig):
        super().__init__()
        width = config.d_model
        self.heads = config.n_heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * config.ff_mult),
                                nn.GELU(approximate="tanh"), nn.Linear(width * config.ff_mult, width))

    def forward(self, x, key_mask, key_penalty=None):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, tokens, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        if key_penalty is not None:
            # Masked keys receive a large negative score through one extra
            # coordinate. The penalty underflows to zero in float32 softmax.
            # Align the augmented head so SDPA can dispatch to FlashAttention.
            size = q.shape[-1]
            padded = (size + 8) // 8 * 8
            q = F.pad(torch.cat((q, torch.ones_like(q[..., :1])), dim=-1), (0, padded - size - 1))
            k = F.pad(torch.cat((k, key_penalty), dim=-1), (0, padded - size - 1))
            v = F.pad(v, (0, padded - size))
            attention = F.scaled_dot_product_attention(q, k, v, scale=size ** -0.5)[..., :size]
        else:
            attention = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        x = x + self.out(attention.transpose(1, 2).reshape(batch, tokens, width))
        return x + self.ff(x)


class ReferenceAttentionBlock(nn.Module):
    def __init__(self, config: STS2ModelConfig):
        super().__init__()
        width = config.d_model
        self.heads = config.n_heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.out.bias)
        self.ff_norm = nn.LayerNorm(width)
        self.ff_in = nn.Linear(width, width * config.ff_mult)
        self.ff_out = nn.Linear(width * config.ff_mult, width)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        batch, tokens, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, tokens, 3, self.heads, width // self.heads)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        attended = _native_sdpa(q, k, v, mask).transpose(1, 2).reshape_as(x)
        x = x + self.out(attended)
        return x + self.ff_out(F.relu(self.ff_in(self.ff_norm(x))))


class CandidateCrossAttention(nn.Module):
    def __init__(self, config: STS2ModelConfig):
        super().__init__()
        width = config.d_model
        self.heads = config.n_heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.bias)

    def forward(self, candidates: Tensor, tokens: Tensor, mask: Tensor) -> Tensor:
        batch, actions, width = candidates.shape
        head_dim = width // self.heads
        q = self.query(candidates).reshape(batch, actions, self.heads, head_dim).transpose(1, 2)
        kv = self.key_value(tokens).reshape(batch, tokens.shape[1], 2, self.heads, head_dim)
        k, v = kv.transpose(1, 3).unbind(2)
        attended = _native_sdpa(q, k, v, mask).transpose(1, 2).reshape_as(candidates)
        return candidates + self.out(attended)


class STS2EntityTransformer(nn.Module):
    def __init__(self, config: STS2ModelConfig | None = None, *, content_table: Tensor | None = None):
        super().__init__()
        self.config = config = config or STS2ModelConfig()
        width = config.d_model
        if config.reference_features:
            self._init_reference()
        else:
            self._init_compact()
        if content_table is not None:
            if content_table.ndim != 2 or content_table.shape[0] != config.vocab_size or not content_table.shape[1]:
                raise ValueError("The content table must have one feature row per vocabulary entry")
            self.content_proj = _zero_linear(content_table.shape[1], width)
        self.register_buffer("content_table", None if content_table is None else content_table.detach().float().clone(),
                             persistent=False)
        if config.future_head:
            self.fh_pred = _score_head(4 * width, width // 2, config.fh_dims)
            self.fh_res = nn.Sequential(nn.Linear(config.fh_dims, 32), nn.GELU(), _zero_linear(32, 1, bias=True))
        if config.value_bins:
            edges = torch.linspace(config.value_min, config.value_max, config.value_bins + 1)
            self.register_buffer("value_edges", edges, persistent=False)
            self.register_buffer("value_centers", (edges[1:] + edges[:-1]) * 0.5, persistent=False)
        if config.obs_coop:
            self.coop_ally_proj = _zero_linear(8, width)
            self.coop_summary_proj = _zero_linear(8, width)
            self.coop_owner_emb = _zero_embedding(3, width)
            self.coop_act_owner_emb = _zero_embedding(3, width)
            if config.reference_features:
                self.coop_p1_pool_emb = nn.Parameter(torch.zeros(1, N_POOLS, width))
                self.coop_p1_pool_n = nn.Parameter(torch.zeros(1, N_POOLS, width))

    def _init_compact(self):
        config = self.config
        width = config.d_model
        self.token_kind = nn.Embedding(256, width)
        self.token_vocab = nn.Embedding(config.vocab_size, width)
        self.token_zone = nn.Embedding(256, width)
        self.token_features = nn.Linear(config.tok_feats, width)
        self.header_features = nn.Linear(config.header_dim, width)
        self.entity_body = nn.ModuleList(EntityAttentionBlock(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(width)
        self.candidate_type = nn.Embedding(256, width)
        self.candidate_vocab = nn.Embedding(config.vocab_size, width)
        self.candidate_features = nn.Linear(config.cand_feats, width)
        self.action_body = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(approximate="tanh"))
        self.action_head = nn.Linear(width, 1)
        self.value_body = nn.Sequential(nn.Linear(width, width), nn.GELU(approximate="tanh"))
        self.value_head = nn.Linear(width, max(1, config.value_bins))

    def forward(self, header, tok_ints, tok_feats, tok_mask, cand_ints, cand_feats, cand_mask,
                *, mode: Tensor | None = None, tok_priv: Tensor | None = None) -> STS2ModelOutput:
        if self.config.reference_features:
            return self._forward_reference(header, tok_ints, tok_feats, tok_mask, cand_ints, cand_feats, cand_mask,
                                           mode, tok_priv)
        return self._forward_compact(header, tok_ints, tok_feats, tok_mask, cand_ints, cand_feats, cand_mask)

    def _forward_compact(self, header, tok_ints, tok_feats, tok_mask, cand_ints, cand_feats, cand_mask):
        prefix = self.header_features(header.float())
        kind, zone, owner = tok_ints[..., 0], tok_ints[..., 2], tok_ints[..., 3]
        ids = tok_ints[..., TOKEN_VOCAB_COLUMN].clamp(0, self.config.vocab_size - 1)
        features = tok_feats
        if self.config.obs_coop:
            p1 = _player_rows(kind, zone, tok_feats, tok_mask) & (tok_feats[..., 15] > 0.5)
            columns = torch.arange(self.config.tok_feats, device=tok_feats.device)
            features = tok_feats.masked_fill(p1[..., None] & (columns >= 6) & (columns < 16), 0)
        tokens = (self.token_kind(kind.clamp(0, 255))
                  + self.token_vocab(ids)
                  + self.token_zone(zone.clamp(0, 255)) + self.token_features(features))
        if self.content_table is not None:
            tokens = tokens + F.embedding(ids, self.content_proj(self.content_table))
        if self.config.obs_coop:
            tokens, team, _, is_2p = self._coop_tokens(tokens, kind, zone, owner, tok_feats, tok_mask)
        tokens = torch.cat((prefix[:, None].to(tokens.dtype), tokens), dim=1)
        key_mask = F.pad(tok_mask, (1, 0), value=True)
        mask = key_penalty = None
        if (prefix.is_cuda and prefix.dtype == torch.bfloat16 and self.config.d_model // self.config.n_heads <= 248
                and os.getenv("OPENSTS_NATIVE_SDPA_MASK") == "0"):
            key_penalty = ((~key_mask[:, None, :, None]).to(prefix.dtype) * -10000).expand(
                -1, self.config.n_heads, -1, -1)
        else:
            # Align the last dimension's backing storage for fused CUDA kernels.
            aligned = ((key_mask.shape[-1] + 7) // 8) * 8
            mask = F.pad(key_mask, (0, aligned - key_mask.shape[-1]))[:, None, None, :key_mask.shape[-1]]
        for block in self.entity_body:
            tokens = block(tokens, mask, key_penalty)
        tokens = self.norm(tokens)
        pooled = (tokens * key_mask[..., None]).sum(1) / key_mask.sum(1, keepdim=True)
        if self.config.obs_coop:
            pooled = torch.where(is_2p[:, None], pooled + self.coop_summary_proj(team), pooled)
        last_entity = (tok_mask.sum(1, keepdim=True) - 1).clamp_min(0)
        references = cand_ints[..., 1:3].long().clamp_min(0).minimum(last_entity[..., None]) + 1
        entities = tokens.gather(1, references.flatten(1)[..., None].expand(-1, -1, tokens.shape[-1]))
        entities = entities.reshape(*references.shape, tokens.shape[-1])
        entities = entities * tok_mask.any(1)[:, None, None, None]
        candidates = (self.candidate_type(cand_ints[..., 0].clamp(0, 255))
                      + self.candidate_vocab(cand_ints[..., CANDIDATE_VOCAB_COLUMN].clamp(0, self.config.vocab_size - 1))
                      + self.candidate_features(cand_feats))
        if self.config.obs_coop:
            candidates = self._coop_actions(candidates, cand_ints, is_2p)
        joint = torch.cat((candidates, entities.flatten(-2), pooled[:, None].expand_as(candidates)), dim=-1)
        logits = self.action_head(self.action_body(joint)).squeeze(-1).float()
        future = None
        if self.config.future_head:
            future, residual = self._future(joint)
            logits = logits + torch.where(header[:, 11:12] != 0, residual.float(), 0.0)
        logits = self._mask_logits(logits, cand_mask)
        value = self.value_head(self.value_body(pooled)).float()
        return STS2ModelOutput(logits, self._read_value(value), value if self.config.value_bins else None, fh_pred=future)

    def _coop_tokens(self, tokens, kind, zone, owner, raw, tok_mask):
        slots, is_2p = _token_player_slots(kind, zone, owner, raw, tok_mask)
        allies, team = _teammate_features(kind, zone, raw, tok_mask)
        updated = tokens + self.coop_ally_proj(allies) + self.coop_owner_emb(slots)
        tokens = torch.where((is_2p[:, None] & tok_mask)[..., None], updated, tokens)
        return tokens, team, slots, is_2p

    def _coop_actions(self, actions, cand_ints, is_2p):
        slots = cand_ints[..., 4].long().clamp(0, 2)
        updated = actions + self.coop_act_owner_emb(slots)
        if is_2p is None:
            return updated
        return torch.where((is_2p[:, None] | (slots > 0))[..., None], updated, actions)

    def _init_reference(self):
        config = self.config
        d = config.d_model
        self.id_emb = nn.Embedding(config.vocab_size, d, padding_idx=0)
        self.aux_emb = nn.Embedding(config.vocab_size, d, padding_idx=0)
        self.kind_emb = nn.Embedding(config.n_kinds, d)
        self.zone_emb = nn.Embedding(config.n_zones, d)
        self.feat = nn.Linear(16, d)
        self.pool_emb = nn.Parameter(torch.zeros(N_POOLS, d))
        self.decision_emb = nn.Embedding(config.n_decisions, d)
        self.mode_emb = nn.Embedding(config.n_modes, d)
        layer = ReferenceAttentionBlock(config)
        self.entity_body = nn.ModuleList([layer, *(deepcopy(layer) for _ in range(config.n_layers - 1))])
        self.norm = nn.LayerNorm(d)
        self.act_emb = nn.Embedding(config.n_actions, d)
        self.cand_id_emb = nn.Embedding(config.vocab_size, d, padding_idx=0)
        self.cand_feat = nn.Linear(4, d)
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_mlp = _score_head(4 * d, 2 * d)
        self.priv_proj = nn.Linear(d, d)
        self.value_mlp = _score_head(2 * d, 2 * d, max(1, config.value_bins))
        self.phi_mlp = _score_head(d, d)
        if config.dual_value_heads or config.macro_attend:
            self.cand_mlp_macro = _score_head(4 * d, 2 * d)
        if config.dual_value_heads:
            self.value_mlp_macro = _score_head(2 * d, 2 * d, max(1, config.value_bins))
        if config.macro_attend:
            self.kind_ext = nn.Embedding(4, d)
            nn.init.normal_(self.kind_ext.weight, std=0.02)
            self.macro_attention = CandidateCrossAttention(config)
        for name in ("boss_emb", "boss2_emb", "hist_n_emb", "hist_e_emb", "enc_next", "enc_bag", "enc_seen"):
            embedding = nn.Embedding(config.vocab_size, d, padding_idx=0)
            nn.init.zeros_(embedding.weight)
            setattr(self, name, embedding)
        for name, size in (("hist_lin", 3), ("stage_lin", 2), ("feat_x", 4), ("feat_c", 4), ("cand_feat_x", 4),
                           ("feat_v11", 20), ("feat_v13", 20), ("feat_v14", 20), ("feat_v15", 20),
                           ("cand_feat_v15", 4), ("priv_enc", 2 * d), ("priv_roll", d)):
            setattr(self, name, _zero_linear(size, d))
        self.move_in, self.move_out = nn.Linear(d, d), _zero_linear(d, d, bias=True)
        self.bind_pw_in, self.bind_pw_out = nn.Linear(d, 2 * d), _zero_linear(2 * d, d, bias=True)
        self.bind_pool_in, self.bind_pool_out = nn.Linear(d, 2 * d), _zero_linear(2 * d, d, bias=True)
        self.pool_n = nn.Parameter(torch.zeros(N_POOLS, d))
        if config.obs_v16:
            self.draw_lin = _zero_linear(2, d)
            self.feat_v16 = _zero_linear(3, d)
            self.cand_feat_v16 = _zero_linear(4, d)
            self.gain_gate = nn.Parameter(torch.zeros(d))
        if config.obs_v17:
            self.shop_lin = _zero_linear(2, d)
            self.pw_order = _zero_linear(1, d)
            self.ret_gate = nn.Parameter(torch.zeros(d))
        if config.obs_v18:
            self.v18_lin = _zero_linear(2, d)
            self.map_v18 = _zero_linear(3, d)
            self.bridge_gate = nn.Parameter(torch.zeros(d))
        if config.obs_v19:
            self.v19_lin = _zero_linear(2, d)
            self.feat_v19 = _zero_linear(8, d)
            self.cand_v19 = _zero_linear(4, d)
            self.shop_gate = nn.Parameter(torch.zeros(d))
        if config.future_content:
            self.fut_emb = nn.Embedding(config.vocab_size, 64, padding_idx=0)
            self.fut_slot = nn.Embedding(FUTURE_SLOTS, 32)
            self.fut_in = nn.Linear(96, d)
            self.fut_out = _zero_linear(d, d)

    def _reference_tokens(self, kind: Tensor, ids: Tensor, zone: Tensor, aux: Tensor, raw: Tensor) -> Tensor:
        cfg = self.config
        cols = torch.arange(cfg.tok_feats, device=raw.device)
        features = _squash(raw)

        def columns(first, end=None):
            return (cols >= first) & (cols < (first + 1 if end is None else end))

        def split(mask):
            nonlocal features
            selected = features * mask
            features = features.masked_fill(mask, 0)
            return selected

        option = kind[..., None] == OPTION
        power = kind[..., None] == POWER
        combat_stat = kind[..., None] == COMBAT_STAT
        creature = kind[..., None] == CREATURE
        v15 = split(((kind[..., None] == ORB) & columns(3)) | ((kind[..., None] == BOARD_CELL) & columns(16, 20))
                    | (power & columns(4, 7)))
        extra = self.feat_v15(v15)
        if cfg.obs_v16:
            v16 = split(option & columns(12, 16))
            gain = raw[..., 15].round().long().clamp(0, cfg.vocab_size - 1)
            extra = extra + self.feat_v16(v16[..., 12:15])
            extra = extra + self.aux_emb(gain) * self.gain_gate * option * (raw[..., 15:16] > 0)
        if cfg.obs_v17:
            extra = extra + self.pw_order(split(power & columns(7))[..., 7:8])
        if cfg.obs_v18:
            extra = extra + self.map_v18(split((kind[..., None] == MAP_NODE) & columns(16, 19))[..., 16:19])
        v19 = split(option & (columns(8, 12) | columns(16, 20)))
        if cfg.obs_v19:
            extra = extra + self.feat_v19(torch.cat((v19[..., 8:12], v19[..., 16:20]), dim=-1))
        v14 = split(((kind[..., None] == RELIC) & columns(3, 8)) | (combat_stat & columns(19)))
        v13 = split((combat_stat & columns(13, 20)) | ((kind[..., None] == ROUTE_SUMMARY) & columns(16, 20))
                    | (power & columns(3)))
        v11 = split((power & columns(2)) | ((kind[..., None] == MOVE) & columns(14, 18))
                    | (creature & (raw[..., 5:6] > 0) & columns(18, 20)) | combat_stat)
        if cfg.obs_coop:
            p1_player = creature & (raw[..., 5:6] > 0.5) & (raw[..., 15:16] > 0.5)
            split(p1_player & columns(6, 16))
        kind_embedding = self.kind_emb(kind.clamp(0, cfg.n_kinds - 1))
        if cfg.macro_attend:
            kind_embedding = torch.where(kind[..., None] >= cfg.n_kinds,
                                         self.kind_ext((kind - cfg.n_kinds).clamp(0, 3)), kind_embedding)
        tail = features[..., 16:20]
        base = (self.id_emb(ids) + self.aux_emb(aux) + self.zone_emb(zone.clamp(0, cfg.n_zones - 1))
                + self.feat(features[..., :16]) + self.feat_x(tail * ~creature) + self.feat_c(tail * creature))
        if self.content_table is not None:
            mapped = self.content_proj(self.content_table)
            base = base + F.embedding(ids, mapped) + F.embedding(aux, mapped)
        return (kind_embedding + torch.where(combat_stat, 0.0, base) + self.feat_v11(v11)
                + self.feat_v13(v13) + self.feat_v14(v14) + extra)

    def _reference_header(self, header: Tensor, kind: Tensor, zone: Tensor, tok_mask: Tensor) -> Tensor:
        cfg = self.config
        version = header[:, :1]
        stats = header.float()
        boss = header[:, 16:18].long().clamp(0, cfg.vocab_size - 1)
        recent = header[:, 21:23].long().clamp(0, cfg.vocab_size - 1)
        features = (self.boss_emb(boss).sum(1) + self.boss2_emb(boss[:, 1])
                    + self.hist_lin(_squash(stats[:, 18:21])) + self.hist_n_emb(recent[:, 0])
                    + self.hist_e_emb(recent[:, 1]) + self.stage_lin(stats[:, 24:26]))
        if cfg.obs_v16:
            old = version[:, 0] < 16
            hand = ((kind == CARD) & (zone == HAND) & tok_mask).sum(1)
            can_draw = torch.where(old, 1.0, stats[:, 26])
            space = torch.where(old, (10 - hand).clamp_min(0), stats[:, 27]) * (header[:, 11] > 0)
            features = features + self.draw_lin(torch.stack((can_draw, space / 10), dim=1))
        if cfg.obs_v17:
            shop = torch.stack((stats[:, 28] / 5, stats[:, 29] / 300), dim=1)
            features = features + self.shop_lin(shop * (version >= 17))
        if cfg.obs_v18:
            rewards = torch.stack((stats[:, 30] / 3, stats[:, 31] / 10), dim=1)
            features = features + self.v18_lin(rewards * (version >= 18))
        if cfg.obs_v19:
            features = features + self.v19_lin(stats[:, 32:34] / 10 * (version >= 19))
        return features

    def _bind_entities(self, x: Tensor, kind: Tensor, owners: Tensor, tok_mask: Tensor, raw: Tensor) -> Tensor:
        cfg = self.config
        owner = owners.clamp(0, x.shape[1] - 1)
        has_owner = tok_mask & (owners >= 0) & (owners < x.shape[1]) & tok_mask.gather(1, owner)
        power = x + self.bind_pw_out(F.gelu(self.bind_pw_in(x)))
        if cfg.obs_v17:
            power = torch.where(((kind == POWER) & (raw[..., 19] > 0))[..., None], power * self.ret_gate, power)
        if cfg.obs_v18:
            power = torch.where(((kind == POWER) & (raw[..., 18] > 0))[..., None], power * self.bridge_gate, power)
        locked = ((kind == POWER) & (raw[..., 17] > 0))[..., None]
        power = torch.where(locked, power * self.shop_gate if cfg.obs_v19 else 0.0, power)
        move = self.move_out(F.gelu(self.move_in(x))).to(x.dtype)
        additions = (power * ((kind == POWER) | (kind == COMBAT_STAT))[..., None] + move * (kind == MOVE)[..., None])
        return x.scatter_add(1, owner[..., None].expand_as(x), additions * has_owner[..., None])

    def _candidate_features(self, cand_ints: Tensor, cand_feats: Tensor, is_2p: Tensor | None = None) -> Tensor:
        cfg = self.config
        action = cand_ints[..., 0]
        ids = cand_ints[..., CANDIDATE_VOCAB_COLUMN].clamp(0, cfg.vocab_size - 1)
        features = _squash(cand_feats)
        tail = features[..., 4:8]
        board = action[..., None] == SELECT_CELL
        buy = (action[..., None] == BUY) & cfg.obs_v16
        act = (self.act_emb(action.clamp(0, cfg.n_actions - 1)) + self.cand_id_emb(ids)
               + self.cand_feat(features[..., :4]) + self.cand_feat_x(tail * ~(board | buy))
               + self.cand_feat_v15(tail * board))
        if cfg.obs_v16:
            act = act + self.cand_feat_v16(tail * buy)
        if cfg.obs_v19:
            act = act + self.cand_v19(features[..., 8:12])
        if cfg.obs_coop:
            act = self._coop_actions(act, cand_ints, is_2p)
        return act

    def _private_features(self, x, ids, kind, draw, tok_mask, raw, tok_priv):
        if tok_priv is None:
            private = self.priv_proj(_masked_mean(x, draw))
            # The compact caller supplies no private records. The corresponding
            # reference projections receive zero and contribute zero.
            blank = x.new_zeros((x.shape[0], x.shape[-1]))
            private = private + self.priv_enc(torch.cat((blank, blank), dim=-1)) + self.priv_roll(blank)
        else:
            weight = torch.where(draw, (-4 * tok_priv[..., 0]).exp(), 0.0)
            top = (x * weight[..., None]).sum(1) / weight.sum(1, keepdim=True).clamp_min(1e-6)
            private = self.priv_proj(top)
            global_mask = tok_mask & (kind == GLOBAL)
            upcoming = tok_priv.round().long().clamp(0, self.config.vocab_size - 1)
            enc = self.priv_enc(self.id_emb(upcoming).flatten(-2))
            rolled = tok_mask & (kind == MOVE) & (tok_priv[..., 0] > 0.5) & (tok_priv[..., 1] > 0)
            moves = self.priv_roll(self.id_emb(ids))
            private = private + (enc * global_mask[..., None]).sum(1) + (moves * rolled[..., None]).sum(1)
        if self.config.future_content:
            offset = raw[..., 0].round().long().clamp(0, 2)
            category = raw[..., 1].round().long().clamp(0, 4)
            order = raw[..., 2].round().long().clamp(0, 7)
            slot = ((offset * 5 + category) * 8 + order) * 2 + (raw[..., 3] > 0.5)
            future = F.gelu(self.fut_in(torch.cat((self.fut_emb(ids), self.fut_slot(slot)), dim=-1)))
            private = private + self.fut_out(_masked_mean(future, tok_mask & (kind == FUTURE_CONTENT)))
        return private

    def _encode_sequence(self, sequence: Tensor, key_mask: Tensor):
        padded_mask = _pad_attention_mask(key_mask)
        for layer in self.entity_body:
            sequence = layer(sequence, padded_mask)
        sequence = self.norm(sequence)
        return sequence, padded_mask, _masked_mean(sequence, key_mask)

    def _encode_reference(self, header, tok_ints, tok_feats, tok_mask, cand_ints, cand_mask, mode):
        cfg = self.config
        kind, ids, zone, owner, aux = tok_ints.long().unbind(-1)
        ids, aux = ids.clamp(0, cfg.vocab_size - 1), aux.clamp(0, cfg.vocab_size - 1)
        in_combat = header[:, 11] != 0
        x = self._reference_tokens(kind, ids, zone, aux, tok_feats)
        is_2p = None
        if cfg.obs_coop:
            x, team, tok_slot, is_2p = self._coop_tokens(x, kind, zone, owner, tok_feats, tok_mask)
        global_mask = tok_mask & (kind == GLOBAL)
        encounter = self.enc_next(ids) * _squash(tok_feats[..., 5:6])
        encounter = encounter + self.enc_bag(ids) * _squash(tok_feats[..., 4:5])
        encounter = encounter + self.enc_seen(ids) * _squash(tok_feats[..., 3:4])
        encounter = (encounter * (tok_mask & (kind == ENCOUNTER_POOL))[..., None]).sum(1)
        header_features = self._reference_header(header, kind, zone, tok_mask) + encounter
        x = x + header_features[:, None] * global_mask[..., None]
        x = self._bind_entities(x, kind, owner, tok_mask, tok_feats)

        card = kind == CARD
        base_pool_mask = torch.stack((card & (zone == DRAW), card & (zone == DISCARD), card & (zone == EXHAUST),
                                      card & (zone == DECK), (kind == RELIC) & (zone == ALLY)), dim=1)
        base_pool_mask = base_pool_mask & tok_mask[:, None]
        p0_pool_mask = base_pool_mask
        if cfg.obs_coop:
            p0_pool_mask = base_pool_mask & (tok_slot != 2)[:, None, :]
        counts = p0_pool_mask.sum(-1, keepdim=True)
        pool_records = x + self.bind_pool_out(F.gelu(self.bind_pool_in(x)))
        pools = (p0_pool_mask.to(x.dtype) @ pool_records) / counts.clamp_min(1)
        pools = pools + self.pool_emb + counts.float().log1p().to(x.dtype) * self.pool_n

        public = tok_mask & (kind != FUTURE_CONTENT) & (kind != ORACLE)
        core = public & ~base_pool_mask.any(1) & (kind != POWER) & (kind != COMBAT_STAT)
        core = core & (kind != MOVE) & (kind != ENCOUNTER_POOL)
        references = cand_ints[..., 1:3].long().flatten(1)
        ref_index = references.clamp(0, x.shape[1] - 1)
        has_ref = (references >= 0) & (references < x.shape[1]) & public.gather(1, ref_index)
        sequence, key_mask = x, core
        if cfg.macro_attend:
            used = x.new_zeros(x.shape[:2]).scatter_add(
                1, ref_index, (has_ref & cand_mask.repeat_interleave(2, dim=1)).to(x.dtype))
            extra = (base_pool_mask[:, 3:].any(1) | (kind == ENCOUNTER_POOL)
                     | ((kind == POWER) & (tok_feats[..., 17] > 0)))
            key_mask = public & (core | (~in_combat[:, None] & extra) | (used > 0))
            boss_ids = header[:, 16:18].long().clamp(0, cfg.vocab_size - 1)
            boss_kind = torch.full_like(boss_ids, BOSS_REF)
            blank = torch.zeros_like(boss_ids)
            boss_feats = F.pad(torch.arange(2, device=x.device, dtype=tok_feats.dtype)[None, :, None]
                               .expand(x.shape[0], -1, -1), (0, cfg.tok_feats - 1))
            boss_tokens = self._reference_tokens(boss_kind, boss_ids, blank, blank, boss_feats)
            sequence = torch.cat((sequence, boss_tokens), dim=1)
            key_mask = torch.cat((key_mask, (boss_ids > 0) & ~in_combat[:, None]), dim=1)
        # A missing global record can occur in padding or a truncated observation.
        fallback = F.pad(_squash(header[:, 6:14].float()), (0, 8))
        global_token = self.feat(fallback) + header_features
        sequence = torch.cat((sequence, global_token[:, None], pools), dim=1)
        token_core = key_mask[:, :x.shape[1]]
        key_mask = torch.cat((key_mask, ~global_mask.any(1, keepdim=True),
                              torch.ones_like(counts.squeeze(-1), dtype=torch.bool)), dim=1)
        legacy_context = legacy_mask = None
        if not cfg.obs_coop:
            context, padded_mask, pooled = self._encode_sequence(sequence, key_mask)
        else:
            p1_pool_mask = base_pool_mask & (tok_slot == 2)[:, None, :]
            p1_counts = p1_pool_mask.sum(-1, keepdim=True)
            p1_pools = (p1_pool_mask.to(x.dtype) @ pool_records) / p1_counts.clamp_min(1)
            p1_pools = p1_pools + self.coop_p1_pool_emb + p1_counts.float().log1p().to(x.dtype) * self.coop_p1_pool_n
            p1_valid = is_2p[:, None].expand(-1, N_POOLS)
            joint_seq = torch.cat((sequence, p1_pools), dim=1)
            joint_key_mask = torch.cat((key_mask, p1_valid), dim=1)
            if torch.compiler.is_compiling():
                # torch.compile: single pass only (1.0x FLOPs, zero graph breaks, never trace stream capture API).
                context, padded_mask, pooled = self._encode_sequence(joint_seq, joint_key_mask)
            elif (sequence.is_cuda and torch.cuda.is_current_stream_capturing()) or bool(is_2p.all()):
                # CUDA Graph capture or pure 2P eager batch: single pass only (1.0x FLOPs, zero host sync).
                context, padded_mask, pooled = self._encode_sequence(joint_seq, joint_key_mask)
            elif not bool(is_2p.any()):
                # Pure 1P batch: single legacy pass (1.0x FLOPs, bit-exact single-player parity).
                context, padded_mask, pooled = self._encode_sequence(sequence, key_mask)
            else:
                # Rare mixed 1P+2P eager batch: evaluate both lengths for bit-exact single-player rows.
                legacy_context, legacy_mask, legacy_pooled = self._encode_sequence(sequence, key_mask)
                joint_context, joint_mask, joint_pooled = self._encode_sequence(joint_seq, joint_key_mask)
                context = torch.where(is_2p[:, None, None], joint_context, F.pad(legacy_context, (0, 0, 0, N_POOLS)))
                padded_mask = joint_mask
                pooled = torch.where(is_2p[:, None], joint_pooled, legacy_pooled)
        decision = header[:, 1].long().clamp(0, cfg.n_decisions - 1)
        mode = torch.zeros_like(decision) if mode is None else mode.long().clamp(0, cfg.n_modes - 1)
        pooled = pooled + self.decision_emb(decision) + self.mode_emb(mode)
        if cfg.obs_coop:
            pooled = torch.where(is_2p[:, None], pooled + self.coop_summary_proj(team), pooled)
        # Keep the pretrained private draw summary on P0. P1's draw has its own pool token.
        return _EncodedObservation(x, context, token_core, padded_mask, pooled, ref_index, has_ref, ids, kind,
                                   p0_pool_mask[:, 0], legacy_context, legacy_mask, is_2p)

    def deck_score(self, header, tok_ints, tok_feats, tok_mask, cand_ints, cand_mask, *, mode: Tensor | None = None):
        """Score a caller-provided deck view with the reference encoder."""
        encoded = self._encode_reference(header, tok_ints, tok_feats, tok_mask, cand_ints, cand_mask, mode)
        return self.phi_mlp(encoded.pooled).squeeze(-1).float()

    def _forward_reference(self, header, tok_ints, tok_feats, tok_mask, cand_ints, cand_feats, cand_mask, mode, tok_priv):
        cfg = self.config
        in_combat = header[:, 11] != 0
        encoded = self._encode_reference(header, tok_ints, tok_feats, tok_mask, cand_ints, cand_mask, mode)
        x = encoded.records
        table = torch.where(encoded.core[..., None], encoded.context[:, :x.shape[1]], x)
        refs = table.gather(1, encoded.references[..., None].expand(-1, -1, x.shape[-1]))
        refs = torch.where(encoded.valid_references[..., None], refs, self.none_ref)
        refs = refs.reshape(x.shape[0], cand_ints.shape[1], -1)
        act = self._candidate_features(cand_ints, cand_feats, encoded.is_2p)
        shared = encoded.pooled[:, None].expand_as(act)
        joint = torch.cat((refs, act, shared), dim=-1)
        logits = self.cand_mlp(joint).squeeze(-1)
        future = None
        if cfg.future_head:
            future, residual = self._future(joint)
            logits = logits + torch.where(in_combat[:, None], residual, 0.0)
        if cfg.dual_value_heads or cfg.macro_attend:
            macro_act = self.macro_attention(act, encoded.context, encoded.mask) if cfg.macro_attend else act
            if cfg.macro_attend and encoded.legacy_context is not None:
                legacy_act = self.macro_attention(act, encoded.legacy_context, encoded.legacy_mask)
                macro_act = torch.where(encoded.is_2p[:, None, None], macro_act, legacy_act)
            macro_logits = self.cand_mlp_macro(torch.cat((refs, macro_act, shared), dim=-1)).squeeze(-1)
            logits = torch.where(in_combat[:, None], logits, macro_logits)
        logits = self._mask_logits(logits.float(), cand_mask)

        private = self._private_features(x, encoded.ids, encoded.kinds, encoded.draw_mask, tok_mask, tok_feats, tok_priv)
        value_input = torch.cat((encoded.pooled, private), dim=-1)
        value = self.value_mlp(value_input).float()
        macro_value = None
        if cfg.dual_value_heads:
            macro = self.value_mlp_macro(value_input).float()
            value = torch.where(in_combat[:, None], value, macro)
            macro_value = self._read_value(macro)
        return STS2ModelOutput(logits, self._read_value(value), value if cfg.value_bins else None, macro_value, future)

    def _future(self, joint: Tensor) -> tuple[Tensor, Tensor]:
        future = self.fh_pred(joint.detach() if self.config.fh_detach else joint)
        return future, self.fh_res(future.detach()).squeeze(-1)

    @staticmethod
    def _mask_logits(logits: Tensor, cand_mask: Tensor) -> Tensor:
        # Padding-only learner rows still require a finite softmax.
        legal = torch.cat((cand_mask[:, :1] | ~cand_mask.any(1, keepdim=True), cand_mask[:, 1:]), dim=1)
        return logits.masked_fill(~legal, torch.finfo(logits.dtype).min)

    def _read_value(self, value: Tensor) -> Tensor:
        if self.config.value_bins:
            return (value.softmax(-1) * self.value_centers).sum(-1)
        return value.squeeze(-1)

    def value_targets(self, returns: Tensor) -> Tensor:
        edges = self.value_edges
        returns = returns.clamp(edges[0], edges[-1])
        cdf = torch.special.ndtr((edges - returns[..., None]) / self.config.value_sigma)
        mass = cdf.diff(dim=-1)
        return mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
