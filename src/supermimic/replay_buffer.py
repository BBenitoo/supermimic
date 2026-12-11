from dataclasses import dataclass

import torch
from tensordict import TensorDict


@dataclass(frozen=True)
class FieldSpec:
  dim: int = 0  # 0 = scalar (no trailing axis); >0 = vector with trailing dim
  dtype: torch.dtype = torch.float32

  def shape(self, num_envs: int, buffer_size: int) -> tuple[int, ...]:
    return (num_envs, buffer_size, self.dim) if self.dim else (num_envs, buffer_size)


class NoValidReplaySequence(RuntimeError):
  """Replay has data but no contiguous window of the requested length."""


class ReplayBuffer:
  """Per-env circular buffer over a TensorDict, with env-stratified window sampling."""

  def __init__(
    self,
    schema: dict[str, FieldSpec],
    buffer_size: int,
    num_envs: int,
    device: str = "cpu",
  ):
    if not {"terminated", "truncated"} <= schema.keys():
      raise ValueError("schema needs 'terminated' and 'truncated'")
    self.num_transitions = 0
    self.buffer_size = buffer_size
    self.num_envs = num_envs
    self.device = device
    self._step = 0
    self._rollout_ends = torch.zeros(buffer_size, dtype=torch.bool, device=device)
    self._storage = TensorDict(
      {
        name: torch.zeros(
          spec.shape(num_envs, buffer_size), dtype=spec.dtype, device=device
        )
        for name, spec in schema.items()
      },
      batch_size=[num_envs, buffer_size],
    )

  def insert(self, td: TensorDict) -> None:
    if td.batch_size != torch.Size([self.num_envs]):
      raise ValueError(
        f"insert expects batch_size=[{self.num_envs}], got {list(td.batch_size)}"
      )
    if set(td.keys()) != set(self._storage.keys()):
      raise ValueError("schema mismatch")
    self._storage[:, self._step] = td
    self._rollout_ends[self._step] = False
    self._step = (self._step + 1) % self.buffer_size
    self.num_transitions = min(self.buffer_size, self.num_transitions + 1)

  def end_rollouts(self) -> None:
    """Prevent replay windows from crossing a reset of the whole simulator."""
    if self.num_transitions:
      self._rollout_ends[(self._step - 1) % self.buffer_size] = True

  def state_dict(self) -> dict:
    n = self.num_transitions
    storage = dict(self._storage.items())
    if n < self.buffer_size:
      # Saving a view would serialize its entire backing storage, including empty
      # slots. Compact on the host to avoid duplicating the replay allocation on GPU.
      storage = {
        name: field[:, :n].to("cpu", copy=True, memory_format=torch.contiguous_format)
        for name, field in storage.items()
      }
    return {
      "storage": storage,
      "step": self._step,
      "num_transitions": n,
      "rollout_ends": self._rollout_ends,
    }

  def load_state_dict(self, state: dict) -> None:
    n, step = state["num_transitions"], state["step"]
    ends = state["rollout_ends"]
    stored = state["storage"]
    target = self._storage[:, :n]
    if (
      not 0 <= n <= self.buffer_size
      or not 0 <= step < self.buffer_size
      or (n < self.buffer_size and step != n)
      or ends.shape != self._rollout_ends.shape
      or ends.dtype != torch.bool
      or stored.keys() != set(target.keys())
      or any(
        stored[name].shape != field.shape or stored[name].dtype != field.dtype
        for name, field in target.items()
      )
    ):
      raise ValueError("Checkpoint replay buffer does not match the current buffer")
    for name, field in target.items():
      field.copy_(stored[name])
    self._rollout_ends.copy_(ends)
    self._step, self.num_transitions = step, n

  def _ends(self) -> torch.Tensor:
    ended = self._storage["terminated"] | self._storage["truncated"]
    return ended.logical_or_(self._rollout_ends)

  def sample_causal(
    self, sequence_length: int, batch_size: int
  ) -> tuple[TensorDict, torch.Tensor]:
    """Sample a window of ``L`` frames ENDING at a uniformly-drawn filled frame.

    The newest frame (index ``-1``) is the sampled "current" state — drawn like
    a 1-step ``sample``, so its distribution is independent of ``L``. Preceding
    slots hold the current frame's real in-episode predecessors; slots before
    the episode start (a stored ``terminated``/``truncated``) or before the
    oldest filled frame are clamped to the first in-episode frame, matching the
    real-sim history ring's reset padding.

    Returns ``(window, padded)``: the ``(B, L)`` window and a ``(B, L)`` bool
    mask that is ``True`` on the clamp-padded slots, so the caller can noise the
    oldest real frame once and share that realization across them.
    """
    L, B, E, T = sequence_length, batch_size, self.num_envs, self.buffer_size
    dev, n = self.device, self.num_transitions
    if L > T:
      raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
    if n < 1:
      raise RuntimeError("sample_causal on empty buffer")
    base = self._step if n == T else 0
    env_idx = torch.randint(E, (B,), device=dev)
    current_age = torch.randint(n, (B,), device=dev)
    ages = current_age[:, None] + (
      torch.arange(L, device=dev) - (L - 1)
    )  # (B, L), newest last
    ended = self._ends()[env_idx[:, None], (base + ages.clamp(min=0)) % T]
    # Reachable = contiguous in-episode suffix ending at the (always-valid) newest
    # frame; a stored done at an earlier slot ends the prior episode there.
    valid = (ages >= 0) & ~ended.bool()
    valid[:, -1] = True
    reachable = torch.cummin(valid.flip(-1).int(), dim=-1).values.flip(-1).bool()
    first_age = torch.where(reachable, ages, current_age[:, None]).amin(
      dim=-1, keepdim=True
    )
    slot = (base + torch.where(reachable, ages, first_age)) % T
    return self._storage[env_idx[:, None], slot], ~reachable

  def sample(self, sequence_length: int, batch_size: int) -> TensorDict:
    L, B, E, T = sequence_length, batch_size, self.num_envs, self.buffer_size
    dev, n = self.device, self.num_transitions
    if L > T:
      raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
    # Index by age (0 = oldest filled, n-1 = newest); slot = (base + age) % T.
    # In age-space windows are linear, so wrap and warm-up collapse into one predicate.
    base = self._step if n == T else 0
    ages = torch.arange(T, device=dev)
    ended = self._ends()[:, (base + ages) % T].long()
    # Interior [a, a+L-2] is done-free iff c[a+L-1] == c[a] (c is cumsum with leading 0).
    c = torch.cat(
      [ended.new_zeros(E, 1), ended.cumsum(1), ended.new_zeros(E, L - 1)], dim=1
    )
    valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n)
    csum = valid.cumsum(dim=1, dtype=torch.long)
    total = csum[:, -1]
    if not (total > 0).any():
      raise NoValidReplaySequence(f"no valid sequences L={L} n={n}")
    env_idx = torch.multinomial((total > 0).float(), B, replacement=True)
    u = (torch.rand(B, device=dev) * total[env_idx].float()).long()
    age_start = torch.searchsorted(csum[env_idx], u[:, None], right=True).squeeze(-1)
    storage_idx = (base + age_start[:, None] + torch.arange(L, device=dev)) % T
    return self._storage[env_idx[:, None], storage_idx]
