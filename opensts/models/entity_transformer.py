"""Entity attention policy with scalar or histogram value prediction."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..env.base import TensorObservation
from .entity_net import EntityActorCritic, EntityNetConfig, ModelOutput


class EntityTransformerActorCritic(EntityActorCritic):
    """An alternate entity actor-critic for the native learner and search interfaces."""

    def __init__(self, config: EntityNetConfig, *, num_layers: int = 2, num_heads: int = 4,
                 distributional_critic: bool = False, num_bins: int = 51,
                 v_min: float = -2.0, v_max: float = 2.0) -> None:
        nn.Module.__init__(self)
        if (min(config.entity_features, config.candidate_features, config.hidden, num_layers, num_heads) < 1
                or config.hidden % num_heads or min(config.context_features, config.private_features) < 0):
            raise ValueError("Invalid model dimensions, layer count or attention head count")
        if distributional_critic and (num_bins < 2 or not math.isfinite(v_max - v_min) or v_min >= v_max):
            raise ValueError("Distributional critics require at least two bins and finite ordered bounds")
        self.config = config
        self.distributional_critic = distributional_critic
        hidden = config.hidden
        self.entity_projection = nn.Linear(config.entity_features, hidden)
        self.state_token = nn.Parameter(torch.zeros(hidden))
        self.context_projection = nn.Linear(config.context_features, hidden) if config.context_features else None
        layer = nn.TransformerEncoderLayer(hidden, num_heads, dim_feedforward=4 * hidden, dropout=0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False)
        # TransformerEncoder clones its first layer. Initialize those copies independently.
        for encoder_layer in self.encoder.layers:
            nn.init.xavier_uniform_(encoder_layer.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(encoder_layer.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(encoder_layer.linear1.weight)
            nn.init.xavier_uniform_(encoder_layer.linear2.weight)
        self.candidate_projection = nn.Linear(config.candidate_features - 1, hidden)
        self.cross_attention = nn.MultiheadAttention(hidden, num_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden)
        self.combat_policy_head = nn.Linear(hidden, 1)
        self.macro_policy_head = nn.Linear(hidden, 1)
        self.critic_body = nn.Linear(hidden + config.private_features, hidden)
        self.combat_value_head = nn.Linear(hidden, num_bins if distributional_critic else 1)
        self.macro_value_head = nn.Linear(hidden, num_bins if distributional_critic else 1)
        self.future_value_head = nn.Linear(hidden, 1) if config.aux_future_value else None
        self.register_buffer("value_atoms", torch.linspace(v_min, v_max, num_bins) if distributional_critic else None)

    def forward(self, obs: TensorObservation) -> ModelOutput:
        batch_shape = obs.legal_mask.shape[:-1]
        batch = math.prod(batch_shape)
        entity_count, candidate_count = obs.entities.shape[-2], obs.candidates.shape[-2]
        entities = obs.entities.reshape(batch, entity_count, self.config.entity_features)
        candidates = obs.candidates.reshape(batch, candidate_count, self.config.candidate_features)
        present = entities.ne(0).any(dim=-1)
        context = self.state_token.expand(batch, -1)
        if self.context_projection is not None:
            context = context + self.context_projection(obs.context.reshape(batch, self.config.context_features))
        # A public state token keeps attention well-defined even for an empty entity set.
        padding = F.pad(~present, (1, 0), value=False)
        encoded = self.encoder(torch.cat((context[:, None], self.entity_projection(entities)), dim=1),
                               src_key_padding_mask=padding)
        state = encoded[:, 0]
        refs = candidates[..., 0].long()
        safe = torch.where((refs >= 0) & (refs < entity_count), refs + 1, 0)
        links = encoded.gather(1, safe[..., None].expand(-1, -1, self.config.hidden))
        valid_links = (safe > 0) & ~padding.gather(1, safe)
        queries = self.candidate_projection(candidates[..., 1:]) + state[:, None] + links * valid_links[..., None]
        attended, _ = self.cross_attention(queries, encoded, encoded, key_padding_mask=padding, need_weights=False)
        actions = self.cross_norm(queries + attended)
        macro = obs.macro_mask.reshape(batch, 1)
        logits = torch.where(macro, self.macro_policy_head(actions).squeeze(-1),
                             self.combat_policy_head(actions).squeeze(-1))
        logits = logits.reshape_as(obs.legal_mask).float().masked_fill(~obs.legal_mask, -torch.inf)
        if self.config.private_features:
            state = torch.cat((state, obs.private.reshape(batch, self.config.private_features)), dim=-1)
        critic = F.silu(self.critic_body(state))
        values = torch.where(macro, self.macro_value_head(critic), self.combat_value_head(critic)).float()
        future = self.future_value_head(critic.detach()).reshape(batch_shape).float() if self.future_value_head else None
        if self.value_atoms is None:
            return ModelOutput(logits, values.reshape(batch_shape), future)
        expectation = values.softmax(dim=-1) @ self.value_atoms.float()
        return ModelOutput(logits, expectation.reshape(batch_shape), future,
                           value_logits=values.reshape(*batch_shape, self.value_atoms.numel()))

    def distributional_loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Mean HL-Gauss cross-entropy with targets clipped to the value support."""
        if self.value_atoms is None:
            raise ValueError("Enable the distributional critic to use histogram loss")
        atoms = self.value_atoms.to(device=logits.device, dtype=torch.float32)
        if logits.shape != (*targets.shape, atoms.numel()):
            raise ValueError("Value logits must have one bin axis beyond the target shape")
        width = (atoms[-1] - atoms[0]) / (atoms.numel() - 1)
        boundaries = (atoms[1:] + atoms[:-1]) * 0.5
        targets = targets.detach().to(atoms).clamp(atoms[0], atoms[-1])
        cdf = torch.special.ndtr((boundaries - targets[..., None]) / (0.75 * width))
        cdf = F.pad(F.pad(cdf, (1, 0), value=0), (0, 1), value=1)
        histogram = cdf.diff(dim=-1)
        return -(histogram * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
