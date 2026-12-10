from mjlab.envs.mdp.actions import JointPositionActionCfg
from supermimic.robots.microduck.microduck_constants import (
    get_microduck_robot_cfg,
    MICRODUCK_ACTION_SCALE,
    make_microduck_action_cfg,
)
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.managers import EventTermCfg
from supermimic.robots.microduck.actuator.events import expand_bam_friction_fields


def microduck_flat_tracking_env_cfg(play: bool = False):

    cfg = make_tracking_env_cfg()

    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=expand_bam_friction_fields,
        mode="startup",
    )

    # Robot Entity
    cfg.scene.entities = {
        "robot": get_microduck_robot_cfg()
    }

    # Action Space
    cfg.actions["joint_pos"] = make_microduck_action_cfg()

    # Root body
    cfg.commands["motion"].anchor_body_name = (
        "trunk_base"
    )

    # Viewer
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance = 0.8

    # Simulation
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4

    # 其他 MicroDuck 环境配置
    # 后续逐步补充

    return cfg