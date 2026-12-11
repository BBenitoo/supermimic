'''
整个文件只负责七件事：
模型加载、关节定义、默认姿态、碰撞参数、执行器、Action Space、Robot Entity。
'''

from copy import deepcopy
from pathlib import Path

import mujoco

from mjlab.entity import (
    EntityArticulationInfoCfg,
    EntityCfg,
)
from mjlab.envs.mdp.actions import (
    JointPositionActionCfg,
)
from mjlab.utils.spec_config import GeomCfg

from .actuator import FrictionDRBamActuatorCfg


# ============================================================
# 1. Robot model
# ============================================================

_ROBOT_DIR = Path(__file__).resolve().parent

MICRODUCK_GROUNDCONTACT_XML = (
    _ROBOT_DIR / "mjcf/robot_groundcontact.xml"
)


def get_ground_pick_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(
        str(MICRODUCK_GROUNDCONTACT_XML)
    )


# ============================================================
# 2. Joint names
# ============================================================

MICRODUCK_ACTUATED_JOINT_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)


# ============================================================
# 3. Default pose
# ============================================================

HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.12),
    joint_pos={
        "left_hip_yaw": 0.0,
        "left_hip_roll": -0.0873,
        "left_hip_pitch": -0.4579,
        "left_knee": -0.0049,
        "left_ankle": 0.4530,
        "neck_pitch": 0.3491,
        "head_pitch": 0.3491,
        "head_yaw": 0.0,
        "head_roll": 0.0,
        "mouth": 0.0,
        "right_hip_yaw": 0.0,
        "right_hip_roll": 0.0873,
        "right_hip_pitch": 0.4579,
        "right_knee": 0.0049,
        "right_ankle": -0.4530,
    },
    joint_vel={".*": 0.0},
)


# ============================================================
# 4. Collision configuration
# ============================================================

FULL_COLLISION = GeomCfg(
    geom_names_expr=(".*_collision",),
    condim={
        r"^(left|right)_foot_collision$": 3,
        ".*_collision": 1,
    },
    priority={
        r"^(left|right)_foot_collision$": 1,
    },
    friction={
        r"^(left|right)_foot_collision$": (1.0,),
    },
)


# ============================================================
# 5. BAM actuator
# ============================================================

METAL_GEAR_PER_JOINT_MOTORS = (
    (
        r"(left|right)_hip_pitch|"
        r"(left|right)_knee|neck_pitch",
        "xl330m288t-MG",
    ),
)
'''
def make_bam_actuator_cfg() -> FrictionDRBamActuatorCfg:
    return FrictionDRBamActuatorCfg(
        motor_name="xl330",
        model="m6",
        per_joint_motors=METAL_GEAR_PER_JOINT_MOTORS,
        target_names_expr=MICRODUCK_ACTUATED_JOINT_NAMES,
        kp_fw=200.0,
        vin_range=(6.5, 8.2),
        vin_drop_gain_range=(0.0, 0.2),
        vin_min=6.0,
        delay_min_lag=3,
        delay_max_lag=6,
    )
'''
def make_bam_actuator_cfg(enable_bam_dr: bool = False) -> FrictionDRBamActuatorCfg:
    return FrictionDRBamActuatorCfg(
        motor_name="xl330",
        model="m6",
        per_joint_motors=METAL_GEAR_PER_JOINT_MOTORS,
        target_names_expr=MICRODUCK_ACTUATED_JOINT_NAMES,

        kp_fw=200.0,

        # Battery voltage
        vin_range=(
            (6.5, 8.2)
            if enable_bam_dr
            else (7.4, 7.4)
        ),

        vin_drop_gain_range=None,
        vin_min=6.0,

        delay_min_lag=0,
        delay_max_lag=0,
    )


# ============================================================
# 6. Action configuration
# ============================================================

MICRODUCK_ACTION_SCALE = {".*": 1.0}


def make_microduck_action_cfg() -> JointPositionActionCfg:
    return JointPositionActionCfg(
        entity_name="robot",
        actuator_names=MICRODUCK_ACTUATED_JOINT_NAMES,
        scale=MICRODUCK_ACTION_SCALE,
        use_default_offset=True,
    )


# ============================================================
# 7. Robot entity
# ============================================================

def get_microduck_robot_cfg(enable_bam_dr: bool = False) -> EntityCfg:
    return EntityCfg(
        spec_fn=get_ground_pick_spec,
        init_state=deepcopy(HOME_FRAME),
        geoms=(deepcopy(FULL_COLLISION),),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                make_bam_actuator_cfg(enable_bam_dr=enable_bam_dr),
                ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )

# Body
MICRODUCK_ROOT_BODY = "trunk_base"
MICRODUCK_TRACKING_BODY_NAMES = (
    "trunk_base",

    # Left leg
    "yaw2roll",
    "hip_l",
    "upper_leg_left",
    "leg_left",
    "ankle_left",

    # Neck and head
    "cable_guide",
    "neck_pitch",
    "yaw_bearing_surface",
    "bottom_head_shell",
    "jaw",

    # Right leg
    "yaw2roll_2",
    "hip_l_2",
    "upper_leg_right",
    "leg_right",
    "ankle_right",
)