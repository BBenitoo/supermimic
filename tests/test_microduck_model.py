import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionAction

from supermimic.robots.microduck.actuator import FrictionDRBamActuator
from supermimic.robots.microduck.microduck_constants import (
  MICRODUCK_ACTUATED_JOINT_NAMES,
  get_ground_pick_spec,
)
from supermimic.tasks.env_cfgs import gencoord_env_cfg


@pytest.mark.parametrize(
  ("device", "num_envs"),
  [
    pytest.param("cpu", 1, id="cpu-single"),
    pytest.param("cpu", 4, id="cpu-parallel"),
    pytest.param(
      "cuda:0",
      4,
      marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
      ),
      id="cuda-parallel",
    ),
  ],
)
def test_microduck_bam_actions_and_physics(device: str, num_envs: int) -> None:
  spec = get_ground_pick_spec()
  task_cfg = gencoord_env_cfg(robot_type="microduck")
  task_cfg.scene.entities["robot"].spec_fn = lambda: spec
  task_cfg.scene.num_envs = num_envs

  # Use the task's physics settings and a default-state reset.
  cfg = ManagerBasedRlEnvCfg(
    decimation=task_cfg.decimation,
    scene=task_cfg.scene,
    actions=task_cfg.actions,
    sim=task_cfg.sim,
    seed=42,
  )
  friction_event = "expand_bam_friction_fields"
  cfg.events[friction_event] = task_cfg.events[friction_event]
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    robot = env.scene["robot"]
    (bam,) = robot.actuators
    action = env.action_manager.get_term("joint_pos")
    assert isinstance(bam, FrictionDRBamActuator)
    assert isinstance(action, JointPositionAction)
    assert env.num_envs == num_envs
    assert "floor" not in robot.geom_names
    assert robot.joint_names == MICRODUCK_ACTUATED_JOINT_NAMES
    assert tuple(action.target_names) == tuple(bam.target_names) == robot.joint_names
    num_joints = len(robot.joint_names)
    expected_joint_ids = list(range(num_joints))
    assert action.target_ids.tolist() == bam.target_ids.tolist() == expected_joint_ids

    scale = action.scale
    assert isinstance(scale, torch.Tensor)
    assert scale.shape == (num_envs, num_joints)
    torch.testing.assert_close(scale, torch.ones_like(robot.data.default_joint_pos))

    sim = env.sim
    assert {"dof_frictionloss", "dof_damping"} <= sim.expanded_fields
    frictionloss = sim.model.dof_frictionloss[:]
    damping = sim.model.dof_damping[:]
    for field in (frictionloss, damping):
      assert field.shape == (num_envs, sim.mj_model.nv)
      assert field.stride(0) > 0  # Each world has its own writable row.

    env.reset()
    initial_pos = robot.data.joint_pos.clone()
    initial_time = sim.data.time[:].clone()

    # Vary both rows and columns to catch broadcasts across worlds or joints.
    joint_actions = torch.linspace(0.05, 0.35, num_joints, device=device)
    world_actions = torch.linspace(1.0, -1.0, num_envs, device=device)
    raw = world_actions[:, None] * joint_actions
    env.action_manager.process_action(raw)
    env.action_manager.apply_action()
    torch.testing.assert_close(
      bam.get_command(robot.data).position_target,
      raw * scale + robot.data.default_joint_pos,
    )

    num_steps = bam.cfg.delay_max_lag // cfg.decimation + 2
    for _ in range(num_steps):
      env.step(raw)

    torch.testing.assert_close(sim.data.time[:], initial_time + num_steps * env.step_dt)
    joint_pos = robot.data.joint_pos
    joint_vel = robot.data.joint_vel
    assert joint_pos.shape == joint_vel.shape == scale.shape
    assert torch.isfinite(joint_pos).all() and torch.isfinite(joint_vel).all()
    assert ((joint_pos - initial_pos).abs().amax(dim=1) > 1.0e-5).all()
    if num_envs > 1:
      assert not torch.allclose(joint_pos[0], joint_pos[-1])

    dof_ids = robot.indexing.joint_v_adr
    torque = sim.data.qfrc_actuator[:, dof_ids]
    assert torch.isfinite(torque).all() and (torque.abs().amax(dim=1) > 0).all()
    assert torch.isfinite(damping[:, dof_ids]).all() and (damping[:, dof_ids] > 0).all()
    friction_rows = sim.data.dof_frictionadr[:, dof_ids].long()
    assert (friction_rows >= 0).all()
    torch.testing.assert_close(
      sim.data.efc.frictionloss[:].gather(1, friction_rows), frictionloss[:, dof_ids]
    )
  finally:
    env.close()


@pytest.fixture
def motion_converter():
  # Import on demand so converter errors surface in its own tests.
  from supermimic.scripts import convert_microduck_motion

  return convert_microduck_motion


@pytest.mark.parametrize("has_mouth", [False, True])
def test_microduck_reference_reorders_position_and_velocity(
  motion_converter, has_mouth
):
  simulation_names = MICRODUCK_ACTUATED_JOINT_NAMES
  source_names = (
    simulation_names if has_mouth else motion_converter.MICRODUCK_REFERENCE_JOINT_NAMES
  )
  source_names = source_names[::-1]
  columns = np.arange(1, len(source_names) + 1, dtype=np.float32)[None, :]
  clip = {
    "joint_names": np.asarray(source_names),
    "joint_pos": columns,
    "joint_vel": -columns,
    "root_pos_w": np.zeros((1, 3), dtype=np.float32),
  }

  aligned = motion_converter.align_microduck_reference(clip, simulation_names)

  assert tuple(aligned["joint_names"]) == simulation_names
  for name in simulation_names:
    dst = simulation_names.index(name)
    expected = columns[0, source_names.index(name)] if name in source_names else 0.0
    assert aligned["joint_pos"][0, dst] == expected
    assert aligned["joint_vel"][0, dst] == -expected


def test_microduck_reference_rejects_a_duplicate_joint_name(motion_converter):
  names = np.asarray(
    (*motion_converter.MICRODUCK_REFERENCE_JOINT_NAMES, "left_hip_yaw")
  )
  with pytest.raises(ValueError, match="names must be unique"):
    motion_converter.align_microduck_reference(
      {"joint_names": names}, MICRODUCK_ACTUATED_JOINT_NAMES
    )
