"""A candidate policy with public actor inputs and optional privileged values."""

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from ..env.base import TensorObservation


@dataclass(frozen=True, slots=True)
class EntityNetConfig:
    entity_features: int
    candidate_features: int
    context_features: int
    private_features: int = 0
    hidden: int = 64
    aux_future_value: bool = False


@dataclass(frozen=True, slots=True)
class ActorCriticOutput:
    logits: Tensor
    value: Tensor
    future_value: Tensor | None = None
    value_logits: Tensor | None = field(default=None, kw_only=True, repr=False)

    def distribution(self) -> Categorical:
        if not torch.isfinite(self.logits).any(dim=-1).all():
            raise ValueError("Each policy row must have at least one finite legal logit")
        return Categorical(logits=self.logits)


ModelOutput = ActorCriticOutput


class EntityActorCritic(nn.Module):
    def __init__(self, config: EntityNetConfig) -> None:
        super().__init__()
        if min(config.entity_features, config.candidate_features, config.hidden) < 1:
            raise ValueError("Entity size, candidate size and hidden size must be positive")
        self.config = config
        hidden = config.hidden
        self.entity_projection = nn.Linear(config.entity_features, hidden)
        self.kind_embedding = nn.Embedding(16, hidden, padding_idx=0)
        self.entity_body = nn.Linear(hidden, hidden)
        self.state_body = nn.Sequential(nn.Linear(hidden + config.context_features, hidden), nn.SiLU(),
                                        nn.Linear(hidden, hidden), nn.SiLU())
        self.candidate_projection = nn.Linear(config.candidate_features - 1, hidden)
        self.cross_body = nn.Linear(2 * hidden, hidden)
        self.combat_query = nn.Linear(hidden, hidden)
        self.macro_query = nn.Linear(hidden, hidden)
        self.combat_policy_head = nn.Linear(hidden, 1)
        self.macro_policy_head = nn.Linear(hidden, 1)
        self.critic_body = nn.Linear(hidden + config.private_features, hidden)
        self.combat_value_head = nn.Linear(hidden, 1)
        self.macro_value_head = nn.Linear(hidden, 1)
        self.future_value_head = nn.Linear(hidden, 1) if config.aux_future_value else None

    def forward(self, obs: TensorObservation) -> ActorCriticOutput:
        kinds = obs.entities[..., 0].long().clamp(0, self.kind_embedding.num_embeddings - 1)
        valid_entities = obs.entities.ne(0).any(dim=-1, keepdim=True)
        entities = torch.nn.functional.silu(self.entity_projection(obs.entities) + self.kind_embedding(kinds))
        entities = torch.nn.functional.silu(self.entity_body(entities)) * valid_entities
        pooled = entities.sum(dim=-2) / valid_entities.sum(dim=-2).clamp_min(1)
        state = self.state_body(torch.cat((pooled, obs.context), dim=-1))
        refs = obs.candidates[..., 0].long()
        # Index zero in the padded matrix is reserved for a candidate with no entity.
        padded = torch.cat((torch.zeros_like(state).unsqueeze(-2), entities), dim=-2)
        safe_refs = torch.where((refs >= 0) & (refs < entities.shape[-2]), refs + 1, 0)
        linked = padded.gather(-2, safe_refs.unsqueeze(-1).expand(*refs.shape, entities.shape[-1]))
        action_features = torch.nn.functional.silu(self.candidate_projection(obs.candidates[..., 1:]))
        keys = torch.nn.functional.silu(self.cross_body(torch.cat((action_features, linked), dim=-1)))
        macro = obs.macro_mask.unsqueeze(-1)
        query = torch.where(macro, self.macro_query(state), self.combat_query(state))
        scores = (keys * query.unsqueeze(-2)).sum(-1) / math.sqrt(self.config.hidden)
        scores = scores + torch.where(macro, self.macro_policy_head(keys).squeeze(-1),
                                      self.combat_policy_head(keys).squeeze(-1))
        value_inputs = torch.cat((state, obs.private), dim=-1) if self.config.private_features else state
        critic = torch.nn.functional.silu(self.critic_body(value_inputs))
        value = torch.where(macro, self.macro_value_head(critic), self.combat_value_head(critic)).squeeze(-1)
        future = self.future_value_head(critic.detach()).squeeze(-1) if self.future_value_head is not None else None
        return ActorCriticOutput(scores.float().masked_fill(~obs.legal_mask, -torch.inf), value.float(), future)
