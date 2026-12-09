import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg

from supermimic.robots.microduck.microduck_constants import (
  MICRODUCK_ACTUATED_JOINT_NAMES,
  MICRODUCK_REFERENCE_JOINT_NAMES,
  align_microduck_reference,
  get_ground_pick_spec,
  get_microduck_robot_cfg,
  make_microduck_action_cfg,
)


def test_microduck_action_targets_reach_bam_in_joint_order():
  spec = get_ground_pick_spec()
  robot_cfg = get_microduck_robot_cfg()
  robot_cfg.spec_fn = lambda: spec
  cfg = ManagerBasedRlEnvCfg(
    decimation=1,
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": robot_cfg},
    ),
    actions={"joint_pos": make_microduck_action_cfg()},
  )
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    robot = env.scene["robot"]
    (bam,) = robot.actuators
    action = env.action_manager.get_term("joint_pos")
    assert "floor" not in robot.geom_names
    assert robot.joint_names == MICRODUCK_ACTUATED_JOINT_NAMES
    assert tuple(action.target_names) == tuple(bam.target_names) == robot.joint_names
    expected_joint_ids = list(range(len(robot.joint_names)))
    assert action.target_ids.tolist() == bam.target_ids.tolist() == expected_joint_ids

    # Distinct per-joint commands reveal shifted or swapped columns.
    raw = torch.arange(len(robot.joint_names), dtype=torch.float32).unsqueeze(0) / 100
    env.action_manager.process_action(raw)
    env.action_manager.apply_action()
    torch.testing.assert_close(
      bam.get_command(robot.data).position_target, raw + robot.data.default_joint_pos
    )
  finally:
    env.close()


@pytest.mark.parametrize("has_mouth", [False, True])
def test_microduck_reference_reorders_position_and_velocity(has_mouth):
  simulation_names = MICRODUCK_ACTUATED_JOINT_NAMES
  source_names = simulation_names if has_mouth else MICRODUCK_REFERENCE_JOINT_NAMES
  source_names = source_names[::-1]
  columns = np.arange(1, len(source_names) + 1, dtype=np.float32)[None, :]
  clip = {
    "joint_names": np.asarray(source_names),
    "joint_pos": columns,
    "joint_vel": -columns,
    "root_pos_w": np.zeros((1, 3), dtype=np.float32),
  }

  aligned = align_microduck_reference(clip, simulation_names)

  assert tuple(aligned["joint_names"]) == simulation_names
  for name in simulation_names:
    dst = simulation_names.index(name)
    expected = columns[0, source_names.index(name)] if name in source_names else 0.0
    assert aligned["joint_pos"][0, dst] == expected
    assert aligned["joint_vel"][0, dst] == -expected


def test_microduck_reference_rejects_a_duplicate_joint_name():
  names = np.asarray((*MICRODUCK_REFERENCE_JOINT_NAMES, "left_hip_yaw"))
  with pytest.raises(ValueError, match="names must be unique"):
    align_microduck_reference({"joint_names": names}, MICRODUCK_ACTUATED_JOINT_NAMES)
