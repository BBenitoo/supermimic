from supermimic.robots.microduck.microduck_constants import (
    get_microduck_robot_cfg,
    make_microduck_action_cfg,
    MICRODUCK_ROOT_BODY,
    MICRODUCK_TRACKING_BODY_NAMES,
)
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.managers import EventTermCfg, SceneEntityCfg
from supermimic.robots.microduck.actuator.events import expand_bam_friction_fields, randomize_bam_friction

ENABLE_BAM_DR = False

BAM_FRICTION_SCALE_RANGE = (0.9, 1.1)

def microduck_flat_tracking_env_cfg(play: bool = False):

    cfg = make_tracking_env_cfg()

    # Robot Entity
    cfg.scene.entities = {"robot": get_microduck_robot_cfg(enable_bam_dr=ENABLE_BAM_DR)}

    # Action Space
    cfg.actions["joint_pos"] = make_microduck_action_cfg()

    # Motion command
    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.anchor_body_name = MICRODUCK_ROOT_BODY
    motion_cmd.body_names = MICRODUCK_TRACKING_BODY_NAMES

    # Observations
    # MicroDuck has no imu_lin_vel sensor.
    for group_name in ("actor", "critic"):
        cfg.observations[group_name].terms.pop("base_lin_vel", None)

    # Domain randomization
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["randomize_bam_friction"] = EventTermCfg(
        func=randomize_bam_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "scale_range": (
                BAM_FRICTION_SCALE_RANGE
                if ENABLE_BAM_DR
                else (1.0, 1.0)
            ),
        },
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )
    cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk_base",)
    
    cfg.events["base_com"].params["ranges"] = {
        0: (-0.003, 0.003),
        1: (-0.003, 0.003),
        2: (-0.005, 0.005),
        }
    cfg.events["foot_friction"].params["ranges"] = (0.8, 1.2)
    cfg.events["encoder_bias"].params["bias_range"] = (-0.01, 0.01)
    cfg.events.pop("push_robot", None)

    # Viewer
    cfg.viewer.body_name = MICRODUCK_ROOT_BODY
    cfg.viewer.distance = 0.8

    # Simulation
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4

    # Termination conditions
    cfg.terminations["anchor_pos"].params["threshold"] = 0.04
    cfg.terminations["anchor_ori"].params["threshold"] = 0.3
    cfg.episode_length_s = 10.0

    # Reset randomization
    motion_cmd.pose_range = {
        "x": (-0.01, 0.01),
        "y": (-0.01, 0.01),
        "z": (-0.003, 0.003),
        "roll": (-0.03, 0.03),
        "pitch": (-0.03, 0.03),
        "yaw": (-0.05, 0.05),
    }
    motion_cmd.velocity_range = {
        "x": (-0.05, 0.05),
        "y": (-0.05, 0.05),
        "z": (-0.03, 0.03),
        "roll": (-0.1, 0.1),
        "pitch": (-0.1, 0.1),
        "yaw": (-0.1, 0.1),
    }
    motion_cmd.joint_position_range = (-0.03, 0.03)

    # Rewards
    cfg.rewards["motion_global_root_pos"].params["std"] = 0.05
    cfg.rewards["motion_body_pos"].params["std"] = 0.03
    cfg.rewards["motion_body_lin_vel"].params["std"] = 0.3

    if play:
        motion_cmd.sampling_mode = "start"

        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.joint_position_range = (0.0, 0.0)

        cfg.observations["actor"].enable_corruption = False

    # 其他 MicroDuck 环境配置
    # 后续逐步补充

    return cfg