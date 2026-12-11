"""Compare MicroDuck's tracking kinematics and reward against the simulator."""

import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

from supermimic.representations import create_representation
from supermimic.sim_context import SimContext
from supermimic.tasks.env_cfgs import gencoord_env_cfg


@pytest.fixture(
  scope="module",
  params=[
    "cpu",
    pytest.param(
      "cuda:0",
      marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
      ),
    ),
  ],
)
def tracking_env(request):
  default_clip = (
    Path(__file__).resolve().parents[1] / "data/microduck/ground_pick_001.npz"
  )
  motion_file = os.environ.get("MICRODUCK_MOTION_FILE")
  if motion_file is None and not default_clip.is_file():
    pytest.skip("Set MICRODUCK_MOTION_FILE to a converted MicroDuck clip")
  cfg = gencoord_env_cfg(play=True, robot_type="microduck")
  cfg.seed = 42
  cfg.scene.num_envs = 4
  cfg.commands["motion"].motion_file = motion_file or str(default_clip)
  env = ManagerBasedRlEnv(cfg=cfg, device=request.param)
  try:
    yield env
  finally:
    env.close()


def test_microduck_reference_fk_matches_native_mujoco(tracking_env):
  env = tracking_env
  command = env.command_manager.get_term("motion")
  assert isinstance(command, MotionCommand)
  motion, robot = command.motion, command.robot
  assert tuple(motion.fk.joint_names) == robot.joint_names
  assert len(robot.joint_names) == 15
  assert len(command.cfg.body_names) == 16
  assert command.motion_anchor_body_index == 0
  assert math.isclose(motion.fps * env.step_dt, 1.0, abs_tol=1e-6)

  model = env.sim.mj_model
  data = mujoco.MjData(model)
  indexing = robot.indexing
  root_q = indexing.free_joint_q_adr.cpu().numpy()
  root_v = indexing.free_joint_v_adr.cpu().numpy()
  joint_q = indexing.joint_q_adr.cpu().numpy()
  joint_v = indexing.joint_v_adr.cpu().numpy()
  body_ids = [model.body(f"robot/{name}").id for name in command.cfg.body_names]
  root_pos = motion.root_pos_w.cpu().numpy()
  root_quat = motion.root_quat_w.cpu().numpy()
  root_lin = motion.root_lin_vel_w.cpu().numpy()
  root_ang = motion.root_ang_vel_w.cpu().numpy()
  joint_pos = motion.joint_pos.cpu().numpy()
  joint_vel = motion.joint_vel.cpu().numpy()
  np.testing.assert_allclose(np.linalg.norm(root_quat, axis=-1), 1.0, atol=1e-6)

  n = motion.time_step_total
  poses = np.empty((n, len(body_ids), 7))
  twists = np.empty((n, len(body_ids), 6))
  for frame in range(n):
    data.qpos[root_q] = np.concatenate((root_pos[frame], root_quat[frame]))
    data.qpos[joint_q] = joint_pos[frame]
    data.qvel[root_v[:3]] = root_lin[frame]
    # MuJoCo free-joint angular qvel is local. The clip stores world angular velocity.
    inverse = root_quat[frame].astype(np.float64) * [1, -1, -1, -1]
    angular_local = np.empty(3)
    mujoco.mju_rotVecQuat(angular_local, root_ang[frame], inverse)
    data.qvel[root_v[3:]] = angular_local
    data.qvel[joint_v] = joint_vel[frame]
    mujoco.mj_forward(model, data)
    poses[frame, :, :3] = data.xpos[body_ids]
    poses[frame, :, 3:] = data.xquat[body_ids]
    for row, body_id in enumerate(body_ids):
      mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, twists[frame, row], 0
      )

  frames = torch.arange(n, device=env.device)
  pos, quat, lin, ang = (value.cpu().numpy() for value in motion.body_state(frames))
  quat_error = np.minimum(
    np.linalg.norm(quat - poses[..., 3:], axis=-1),
    np.linalg.norm(quat + poses[..., 3:], axis=-1),
  )
  for label, errors, atol in (
    ("position (m)", np.linalg.norm(pos - poses[..., :3], axis=-1), 2e-6),
    ("orientation (rad)", 4 * np.arcsin(quat_error / 2), 2e-6),
    ("linear velocity (m/s)", np.linalg.norm(lin - twists[..., 3:], axis=-1), 2e-5),
    ("angular velocity (rad/s)", np.linalg.norm(ang - twists[..., :3], axis=-1), 2e-5),
  ):
    frame, row = np.unravel_index(errors.argmax(), errors.shape)
    error = errors[frame, row]
    result = f"{label}: {error:.3e} at frame {frame}, {command.cfg.body_names[row]}"
    print(f"{env.device} FK ({n} frames): {result}")
    assert error < atol, result


def test_microduck_synchronized_sim_and_world_model_reward(tracking_env):
  env = tracking_env
  env.reset()
  command = env.command_manager.get_term("motion")
  assert isinstance(command, MotionCommand)
  motion, robot = command.motion, command.robot
  last_frame = motion.time_step_total - 1
  frames = torch.linspace(0, last_frame, env.num_envs, device=env.device).long()
  command.set_time_steps(slice(None), frames)
  rep = create_representation(
    "gencoord",
    13 + 2 * len(robot.joint_names),
    num_actions=env.action_manager.total_action_dim,
    dt=env.step_dt,
    decimation=env.cfg.decimation,
    default_joint_pos=robot.data.default_joint_pos[0],
    actor_obs_mode="proprio",
  )
  rep.bind(env, SimContext.from_env(env))
  reference = motion.body_state(frames)
  root = torch.cat(
    (
      command.anchor_pos_w,
      command.anchor_quat_w,
      reference[2][:, 0],
      reference[3][:, 0],
    ),
    dim=-1,
  )
  q, v = command.joint_pos, command.joint_vel
  zero = torch.zeros_like(q)
  manager = env.reward_manager

  def evaluate(label, state=root, position=q, velocity=v, action=zero, previous=zero):
    robot.write_root_state_to_sim(state)
    robot.write_joint_state_to_sim(position, velocity)
    env.sim.forward()
    command.update_relative_body_poses()
    env.action_manager.process_action(previous)
    env.action_manager.process_action(action)
    sim_reward = manager.compute(env.step_dt).clone()
    full_state = env.observation_manager.compute_group("full_state")
    rep_state = rep.represent(full_state)
    model_reward = rep.compute_wm_reward_from_reference(
      rep_state,
      rep.extract_aux_state(full_state),
      rep.joint_state(rep_state),
      action,
      previous,
      *reference,
    )
    result = dict(
      zip(manager.active_terms, manager.term_rewards.unbind(-1), strict=True)
    )
    error = (sim_reward - model_reward).abs().max()
    print(
      f"{env.device} {label}: reward {sim_reward.tolist()}, max parity error {error:.3e}"
    )
    torch.testing.assert_close(model_reward, sim_reward, rtol=0, atol=1e-6)
    return result

  exact = evaluate("reference")
  for name, term in exact.items():
    if name.startswith("motion_"):
      torch.testing.assert_close(
        term, torch.full_like(term, env.cfg.rewards[name].weight * env.step_dt)
      )

  shifted = root.clone()
  shifted[:, 0] += 0.05
  xy = evaluate("root x +0.05 m", state=shifted)
  torch.testing.assert_close(
    xy["motion_global_root_pos"], exact["motion_global_root_pos"] / math.e
  )
  torch.testing.assert_close(xy["motion_body_pos"], exact["motion_body_pos"])

  shifted = root.clone()
  shifted[:, 2] += 0.03
  height = evaluate("root z +0.03 m", state=shifted)
  torch.testing.assert_close(
    height["motion_global_root_pos"], exact["motion_global_root_pos"] * math.exp(-0.36)
  )
  torch.testing.assert_close(
    height["motion_body_pos"], exact["motion_body_pos"] / math.e
  )

  yaw = quat_from_euler_xyz(zero[:, 0], zero[:, 0], zero[:, 0] + 0.4)
  turned = torch.cat(
    (
      root[:, :3],
      quat_mul(yaw, root[:, 3:7]),
      quat_apply(yaw, root[:, 7:10]),
      quat_apply(yaw, root[:, 10:13]),
    ),
    dim=-1,
  )
  heading = evaluate("root yaw +0.4 rad", state=turned)
  torch.testing.assert_close(
    heading["motion_global_root_ori"], exact["motion_global_root_ori"] / math.e
  )
  for name in (
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
  ):
    torch.testing.assert_close(heading[name], exact[name])

  hip = robot.joint_names.index("left_hip_pitch")
  altered = q.clone()
  altered[:, hip] += 0.35
  pose = evaluate("hip position +0.35 rad", position=altered)
  assert (pose["motion_body_pos"] < exact["motion_body_pos"]).all()
  assert (pose["motion_body_ori"] < exact["motion_body_ori"]).all()
  altered = v.clone()
  altered[:, hip] += 4.0
  twist = evaluate("hip velocity +4 rad/s", velocity=altered)
  assert (twist["motion_body_lin_vel"] < exact["motion_body_lin_vel"]).all()
  assert (twist["motion_body_ang_vel"] < exact["motion_body_ang_vel"]).all()

  previous = zero + 0.15
  action = zero - 0.1
  rate = evaluate("action change", action=action, previous=previous)
  torch.testing.assert_close(
    rate["action_rate_l2"], -0.1 * env.step_dt * (action - previous).square().sum(-1)
  )

  altered = q.clone()
  upper = robot.data.soft_joint_pos_limits[:, hip, 1]
  previous_excess = (q[:, hip] - upper).clamp_min(0) + (
    robot.data.soft_joint_pos_limits[:, hip, 0] - q[:, hip]
  ).clamp_min(0)
  altered[:, hip] = upper + 0.1
  limit = evaluate("hip exceeds soft limit by 0.1 rad", position=altered)
  torch.testing.assert_close(
    limit["joint_limit"],
    exact["joint_limit"] - 2 * env.step_dt * (0.1 - previous_excess),
  )
