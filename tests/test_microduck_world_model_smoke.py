"""Exercise the MicroDuck training pipeline with real simulator transitions."""

import os
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from supermimic.envs.world_model_env import sample_start
from supermimic.learners.policy_learner import BpttPolicyLearner, BpttPolicyLearnerCfg
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import create_env
from supermimic.tasks import TASK_ID


@pytest.mark.parametrize(
  ("device", "actor_obs", "history_length"),
  [
    pytest.param("cpu", "rep_state", 1, id="cpu-rep-state"),
    pytest.param("cpu", "proprio", 3, id="cpu-proprio-history"),
    pytest.param(
      "cuda:0",
      "proprio",
      3,
      id="cuda-proprio-history",
      marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
      ),
    ),
  ],
)
def test_microduck_world_model_training_step(device, actor_obs, history_length):
  default_clip = (
    Path(__file__).resolve().parents[1] / "data/microduck/ground_pick_001.npz"
  )
  motion_file = os.environ.get("MICRODUCK_MOTION_FILE")
  if motion_file is None and not default_clip.is_file():
    pytest.skip("Set MICRODUCK_MOTION_FILE to a converted MicroDuck clip")

  args = TrainConfig.from_task(TASK_ID)
  args.env.commands["motion"].motion_file = motion_file or str(default_clip)
  args.env.commands["motion"].sampling_mode = "start"
  args.env.seed = 42
  args.env.episode_length_s = 0.16
  cfg = args.runner
  cfg.sampling_mode = "start"
  cfg.actor_obs = actor_obs
  cfg.history_length = history_length
  cfg.buffer_size = 13
  # The CUDA case exercises the Muon path used by the full training networks.
  hidden_dims = (32, 32, 32) if device.startswith("cuda") else (32, 32)
  cfg.dynamics_hidden_dims = hidden_dims
  cfg.actor_hidden_dims = hidden_dims
  cfg.critic_hidden_dims = (32,)
  cfg.latent_dim = 8
  cfg.wm.horizon = 4
  cfg.wm.batch_size = 8
  cfg.wm.num_batches = 1
  cfg.policy.horizon = 4
  cfg.policy.batch_size = 8

  env = create_env(args.env, num_envs=4, device=device)
  try:
    runner = SuperMimicRunner(env, cfg, task_id=TASK_ID, device=device)
    # Use the eager CPU path and leave compilation and graph capture on for CUDA.
    stance = (
      torch.compiler.set_stance("force_eager") if device == "cpu" else nullcontext()
    )
    with stance:
      _exercise_pipeline(runner)
  finally:
    env.close()


def _exercise_pipeline(runner: SuperMimicRunner) -> None:
  cfg, env, buffer = runner.cfg, runner.env, runner.replay_buffer
  wm = runner.wm_env
  rep, dynamics = wm.representation, wm.dynamics
  policy = runner.policy_learner
  actor, critic = policy.actor, policy.critic
  assert (rep.full_state_dim, rep.rep_state_dim, rep.prediction_dim) == (43, 40, 21)
  assert env.num_actions == 15
  assert actor.obs_dim == (51 if cfg.actor_obs == "proprio" else 40)
  assert actor.task_specs[0].goal_dim == 360

  sim_obs, _ = env.reset()
  runner._seed_sim_history()
  with torch.no_grad():
    full_state = sim_obs["full_state"]
    rep_state = rep.represent(full_state)
    aux_state = rep.extract_aux_state(full_state)
    times = runner.motion_cmd.time_steps
    sim_ctx = runner._sim_context.read(env.unwrapped)
    wm_goal, actor_goal = rep.compute_wm_goal(runner.motion, times, aux_state)
    torch.testing.assert_close(wm_goal, sim_obs["goal"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actor_goal, extract_actor_goal(sim_obs["goal"]))
    if cfg.actor_obs == "proprio":
      sensor = rep.compute_actor_sensor(
        rep_state,
        sim_ctx,
        aux_state=aux_state,
        joint_state=rep.joint_state(rep_state),
        last_action=runner.action_manager.action,
      )
      torch.testing.assert_close(sensor, sim_obs["actor"], atol=1e-6, rtol=1e-5)
  collected = 0
  saw_boundary = torch.zeros((), dtype=torch.bool, device=env.device)
  for _ in range(24):
    collected += runner.step()
    saw_boundary |= env.unwrapped.termination_manager.dones.any()
  assert collected == 96
  assert saw_boundary
  assert buffer.num_transitions == cfg.buffer_size
  assert dynamics.action_normalizer.count.item() == collected
  assert actor.obs_normalizer.count.item() == collected

  # The ring has wrapped and contains episode boundaries. A sampled Dynamics
  # window must still pair every observation with the action that preceded it.
  batch = buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
  assert batch.batch_size == (8, 4)
  assert batch["state"].shape == (8, 4, 43)
  assert batch["action"].shape == (8, 4, 15)
  assert batch["sim_ctx"].shape == (8, 4, 21)
  assert batch["motion_time"].dtype == torch.long
  assert batch["terminated"].dtype == batch["truncated"].dtype == torch.bool
  assert not (batch["terminated"] | batch["truncated"])[:, :-1].any()
  torch.testing.assert_close(
    batch["motion_time"].diff(dim=1), torch.ones_like(batch["motion_time"][:, 1:])
  )
  torch.testing.assert_close(batch["action"][:, :-1], batch["prev_action"][:, 1:])
  assert torch.isfinite(batch["state"]).all() and torch.isfinite(batch["sim_ctx"]).all()

  starts = sample_start(buffer, cfg.history_length, cfg.policy.batch_size)
  if cfg.history_length > 1:
    assert starts["sensor_window"].shape == (8, cfg.history_length, 51)
    assert not starts["pad_mask"][:, -1].any()
    torch.testing.assert_close(starts["sensor_window"][:, -1], starts["actor_obs"])
  else:
    assert "actor_obs" not in starts.keys()

  # Check the imagined observation and action interfaces before optimizing.
  with torch.no_grad():
    obs = wm.reset(starts)
    assert obs["history"].shape == (8, cfg.history_length, actor.obs_dim)
    assert obs["goal_motion"].shape == (8, 360)
    assert obs["critic"].shape == (8, 451)
    goal_start = rep.rep_state_dim
    critic_goal = obs["critic"][:, goal_start : goal_start + wm_goal.shape[-1]]
    torch.testing.assert_close(obs["goal_motion"], extract_actor_goal(critic_goal))
    assert critic(obs["critic"]).shape == (8, 1)
    for _ in range(cfg.policy.horizon):
      actions = actor(obs)
      assert actions.shape == (8, 15) and torch.isfinite(actions).all()
      obs, rewards, done_prob = wm.step(actions)
      assert rewards.shape == done_prob.shape == (8,)
      assert torch.isfinite(rewards).all()
      assert ((done_prob >= 0) & (done_prob <= 1)).all()
      target_joints = torch.cat(
        [wm.motion.joint_pos[wm.motion_times], wm.motion.joint_vel[wm.motion_times]],
        dim=-1,
      )
      torch.testing.assert_close(
        obs["goal_motion"][:, : target_joints.shape[-1]], target_joints
      )
      assert torch.isfinite(wm.rep_state).all() and torch.isfinite(wm.aux_state).all()
      quat = wm.aux_state[:, 3:7]
      torch.testing.assert_close(quat.norm(dim=-1), torch.ones_like(quat[:, 0]))

  # CUDA capture starts on update four. Update five replays the graph after
  # fresh collection has also updated the input normalizers in place.
  updates = 5 if starts["state"].is_cuda else 1
  dynamics_weight = next(dynamics.parameters())
  actor_weight = next(actor.decoder.parameters())
  critic_weight = next(critic.parameters())
  for _ in range(updates):
    runner.step()
    batch = buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
    starts = sample_start(buffer, cfg.history_length, cfg.policy.batch_size)
    old_dynamics, old_actor, old_critic = (
      param.detach().clone() for param in (dynamics_weight, actor_weight, critic_weight)
    )
    wm_stats = runner.world_model_learner.update([batch])
    assert all(param.requires_grad for param in dynamics.parameters())
    assert torch.isfinite(dynamics_weight).all()
    assert not torch.equal(dynamics_weight, old_dynamics)
    torch.testing.assert_close(actor_weight, old_actor, atol=0, rtol=0)
    torch.testing.assert_close(critic_weight, old_critic, atol=0, rtol=0)
    updated_dynamics = dynamics_weight.detach().clone()
    policy_stats = policy.update([starts])
    torch.testing.assert_close(dynamics_weight, updated_dynamics, atol=0, rtol=0)
    assert all(not param.requires_grad for param in dynamics.parameters())
    assert not torch.equal(actor_weight, old_actor)
    assert not torch.equal(critic_weight, old_critic)
    assert torch.isfinite(actor_weight).all() and torch.isfinite(critic_weight).all()
    assert torch.isfinite(torch.stack(list((wm_stats | policy_stats).values()))).all()
    assert policy_stats["Policy/grad_norm"] > 0
  if starts["state"].is_cuda:
    assert runner.world_model_learner._captured_update._graph is not None
    assert policy._captured_update._graph is not None

  # Only the first action depends on the actor. On the third step the
  # action-rate penalty is zero, so the reward reaches it via the learned state.
  obs = wm.reset(starts)
  goal = obs["goal_motion"].requires_grad_()
  first_action = actor(obs)
  wm.step(first_action)
  wm.step(first_action.detach())
  _, late_reward, _ = wm.step(first_action.detach())
  encoder_weight = next(actor.encoders["motion"].parameters())
  action_grad, goal_grad, encoder_grad = torch.autograd.grad(
    late_reward.mean(), (first_action, goal, encoder_weight)
  )
  for grad in (action_grad, goal_grad, encoder_grad):
    assert torch.isfinite(grad).all() and grad.norm() > 0

  if runner.device == "cpu" and cfg.actor_obs == "rep_state":
    # Hold the replay starts and dynamics fixed and optimize the return with BPTT.
    bptt = BpttPolicyLearner(
      actor, wm, BpttPolicyLearnerCfg(lr=1e-3, horizon=cfg.policy.horizon)
    )
    returns = [bptt.update([starts])["Policy/reward"] for _ in range(6)]
    assert returns[-1] > returns[0]
    torch.testing.assert_close(dynamics_weight, updated_dynamics, atol=0, rtol=0)
    print(f"CPU fixed-start return/dt/step: {returns[0]:.4f} -> {returns[-1]:.4f}")

  print(
    f"{runner.device} smoke: collected={collected}, updates={updates}, "
    f"state loss={wm_stats['Loss/state'].item():.4g}, "
    f"actor grad norm={policy_stats['Policy/grad_norm'].item():.4g}, "
    f"critic loss={policy_stats['Policy/value_function'].item():.4g}, "
    f"late reward -> first action grad={action_grad.norm():.4g}"
  )
