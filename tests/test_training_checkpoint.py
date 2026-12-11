import multiprocessing
import os
import signal
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
import wandb

from supermimic.runners import supermimic_runner
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.runners.training_checkpoint import (
  CHECKPOINT_NAME,
  CHECKPOINT_VERSION,
  load_training_checkpoint,
  resolve_training_checkpoint,
  save_training_checkpoint,
)
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env
from supermimic.tasks import TASK_ID


@pytest.mark.parametrize(
  ("device", "stop_signal"),
  [
    ("cpu", signal.SIGINT),
    pytest.param(
      "cuda:0",
      signal.SIGTERM,
      marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
      ),
    ),
  ],
)
def test_training_resumes_after_signal(tmp_path, device, stop_signal):
  default_clip = (
    Path(__file__).resolve().parents[1] / "data/microduck/ground_pick_001.npz"
  )
  clip = Path(os.environ.get("MICRODUCK_MOTION_FILE", default_clip)).resolve()
  if not clip.is_file():
    pytest.skip("A converted MicroDuck clip is needed")

  args = (tmp_path, clip, device, stop_signal)
  if device == "cpu":
    _exercise_training_resume(*args)
    return

  # Start with a fresh CUDA context, as a training job does. Earlier tests can
  # leave process-wide PyTorch graph allocator state behind.
  process = multiprocessing.get_context("spawn").Process(
    target=_exercise_training_resume, args=args
  )
  process.start()
  try:
    process.join(timeout=300)
    assert process.exitcode == 0
  finally:
    if process.is_alive():
      process.kill()
      process.join()
    process.close()


def _exercise_training_resume(tmp_path, clip, device, stop_signal):
  with pytest.MonkeyPatch.context() as monkeypatch:
    _run_training_resume(tmp_path, clip, device, stop_signal, monkeypatch)


def _run_training_resume(tmp_path, clip, device, stop_signal, monkeypatch):
  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(SuperMimicRunner, "_init_wandb", lambda *_: None)
  monkeypatch.setattr(SuperMimicRunner, "_export_checkpoint", lambda *_: [])
  monkeypatch.setattr(supermimic_runner, "log_model_artifact", lambda _: None)
  monkeypatch.setattr(wandb, "log", lambda *_, **__: None)
  monkeypatch.setattr(wandb, "finish", lambda: None)

  def make_runner(target, resume_from=None):
    args = TrainConfig.from_task(TASK_ID)
    args.env.commands["motion"].motion_file = str(clip)
    args.env.commands["motion"].sampling_mode = "external"
    args.env.seed = 42
    args.env.episode_length_s = 0.32
    cfg = args.runner
    cfg.max_iterations = target
    cfg.resume_from = resume_from
    cfg.save_interval = 7
    cfg.log_interval = 4
    cfg.buffer_size = 9
    cfg.replay_ratio = 4
    cfg.return_sampler.horizon = 3
    hidden_dims = (32, 32, 32) if device.startswith("cuda") else (32, 32)
    cfg.dynamics_hidden_dims = cfg.actor_hidden_dims = hidden_dims
    cfg.critic_hidden_dims = (32,)
    cfg.latent_dim = 8
    cfg.wm.horizon = cfg.policy.horizon = 3
    cfg.wm.batch_size = cfg.policy.batch_size = 4
    cfg.wm.num_batches = 1
    return SuperMimicRunner(
      create_env(args.env, 4, device), cfg, TASK_ID, device=device
    )

  log_root = tmp_path / "logs" / TASK_ID
  stance = (
    torch.compiler.set_stance("force_eager") if device == "cpu" else nullcontext()
  )
  with stance:
    first = make_runner(20)
    first_step = first.step

    def signal_during_step():
      if first.env.unwrapped.common_step_counter == 10:
        assert (
          load_training_checkpoint(resolve_training_checkpoint("latest", log_root))[
            "progress"
          ]["next_step"]
          == 8
        )
        signal.raise_signal(stop_signal)
      return first_step()

    previous_handler = signal.getsignal(stop_signal)
    monkeypatch.setattr(first, "step", signal_during_step)
    assert first.run() == stop_signal
    assert signal.getsignal(stop_signal) == previous_handler
    path = resolve_training_checkpoint("latest", log_root)
    checkpoint = load_training_checkpoint(path)
    assert checkpoint["progress"]["next_step"] == 11
    assert checkpoint["progress"]["total_timesteps"] == 44
    assert checkpoint["replay_buffer"]["num_transitions"] == 9
    assert checkpoint["replay_buffer"]["step"] == 2
    assert checkpoint["sampler"]["effort"].sum() > 0

    resumed = make_runner(15, "latest")
    resumed_step = resumed.step

    def check_state_before_first_new_step():
      if resumed.env.unwrapped.common_step_counter == 11:
        policy = resumed.policy_learner
        for name, module in (("actor", policy.actor), ("critic", policy.critic)):
          torch.testing.assert_close(
            module.state_dict(), checkpoint[name], check_device=False
          )
        torch.testing.assert_close(
          resumed._wm.bundle(), checkpoint["world_model"], check_device=False
        )
        for key, optimizers in resumed._optimizers().items():
          for optimizer, saved in zip(
            optimizers, checkpoint["optimizers"][key], strict=True
          ):
            assert saved["state"]
            restored = optimizer.state_dict()
            torch.testing.assert_close(
              restored["state"], saved["state"], check_device=False
            )
            for group, saved_group in zip(
              restored["param_groups"], saved["param_groups"], strict=True
            ):
              for name, value in group.items():
                if isinstance(value, torch.Tensor):
                  torch.testing.assert_close(
                    value, saved_group[name], check_device=False
                  )
                  assert value.device == torch.device(device)
                else:
                  assert value == saved_group[name]
        replay = resumed.replay_buffer.state_dict()
        torch.testing.assert_close(
          replay["storage"], checkpoint["replay_buffer"]["storage"], check_device=False
        )
        assert replay["rollout_ends"][1]
        torch.testing.assert_close(
          resumed._sampler.state_dict(), checkpoint["sampler"], check_device=False
        )
      return resumed_step()

    monkeypatch.setattr(resumed, "step", check_state_before_first_new_step)
    assert resumed.run() is None

  new_path = resolve_training_checkpoint("latest", log_root)
  assert new_path != path
  after_resume = load_training_checkpoint(new_path)
  assert after_resume["progress"]["next_step"] == 15
  assert after_resume["progress"]["total_timesteps"] == 60
  assert (
    after_resume["progress"]["ratio_previous_step"]
    > checkpoint["progress"]["ratio_previous_step"]
  )
  assert after_resume["replay_buffer"]["step"] == 6
  assert not torch.equal(
    after_resume["actor"]["decoder.0.weight"], checkpoint["actor"]["decoder.0.weight"]
  )


def test_failed_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
  path = tmp_path / CHECKPOINT_NAME
  original = {"version": CHECKPOINT_VERSION, "progress": {"next_step": 5}}
  save_training_checkpoint(path, original)

  def fail_mid_write(_state, file):
    file.write(b"partial checkpoint")
    raise OSError("disk full")

  monkeypatch.setattr(torch, "save", fail_mid_write)
  with pytest.raises(OSError, match="disk full"):
    save_training_checkpoint(path, {"version": CHECKPOINT_VERSION})
  assert load_training_checkpoint(path) == original
  assert list(tmp_path.iterdir()) == [path]
