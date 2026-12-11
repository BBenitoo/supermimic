"""Local training snapshots and cooperative shutdown."""

from __future__ import annotations

import os
import random
import signal
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

CHECKPOINT_NAME = "training_checkpoint.pt"
CHECKPOINT_VERSION = 1


def resolve_training_checkpoint(source: str, log_root: Path) -> Path:
  if source == "latest":
    paths = sorted(log_root.glob(f"*/{CHECKPOINT_NAME}"), reverse=True)
    if not paths:
      raise FileNotFoundError(f"No training checkpoint under {log_root}")
    return paths[0]
  path = Path(source).expanduser()
  if path.is_dir():
    path /= CHECKPOINT_NAME
  if not path.is_file():
    raise FileNotFoundError(f"No training checkpoint at {path}")
  return path


def save_training_checkpoint(path: Path, state: dict) -> None:
  """Publish a complete new snapshot while retaining the previous one on failure."""
  f = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
  temp_path = Path(f.name)
  try:
    with f:
      torch.save(state, f)
      f.flush()
      os.fsync(f.fileno())
    temp_path.replace(path)
  finally:
    temp_path.unlink(missing_ok=True)


def load_training_checkpoint(path: Path) -> dict:
  # Map replay storage from disk and copy it straight to its destination instead
  # of materializing a second full replay buffer in CPU or GPU memory.
  state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
  if not isinstance(state, dict) or state.get("version") != CHECKPOINT_VERSION:
    raise ValueError(f"{path} is not a supported full training checkpoint")
  return state


def rng_state(device: str) -> dict:
  kind, keys, pos, has_gauss, cached = np.random.get_state()
  return {
    "python": random.getstate(),
    "numpy": (kind, keys.tolist(), pos, has_gauss, cached),
    "torch": torch.get_rng_state(),
    "cuda": torch.cuda.get_rng_state(device)
    if torch.device(device).type == "cuda"
    else None,
  }


def restore_rng_state(state: dict, device: str) -> None:
  random.setstate(state["python"])
  kind, keys, pos, has_gauss, cached = state["numpy"]
  np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
  torch.set_rng_state(state["torch"])
  if state["cuda"] is not None and torch.device(device).type == "cuda":
    torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def defer_interrupts() -> Iterator[Callable[[], signal.Signals | None]]:
  """Let the training loop finish its current iteration before saving."""
  received: signal.Signals | None = None

  def handle(signum: int, _frame: object) -> None:
    nonlocal received
    if received is None:
      received = signal.Signals(signum)

  signals = (signal.SIGINT, signal.SIGTERM)
  previous = {sig: signal.getsignal(sig) for sig in signals}
  try:
    for sig in signals:
      signal.signal(sig, handle)
    yield lambda: received
  finally:
    for sig, handler in previous.items():
      signal.signal(sig, handler)
