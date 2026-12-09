from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from bam.mjlab import BamActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp import JointPositionActionCfg
from mjlab.utils.spec_config import GeomCfg

from .actuator import BacklashEncoderBamActuatorCfg

_LEFT_LEG_JOINT_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
)
_HEAD_JOINT_NAMES = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
_RIGHT_LEG_JOINT_NAMES = (
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
_MOUTH_JOINT_NAME = "mouth"
_MOUTH_HOME_POS = 0.0

# Column order recorded in ground_pick_001.npz. Each clip supplies its own names.
MICRODUCK_REFERENCE_JOINT_NAMES = (
    *_LEFT_LEG_JOINT_NAMES,
    *_HEAD_JOINT_NAMES,
    *_RIGHT_LEG_JOINT_NAMES,
)
# Joint membership for BAM and the action term. mjlab resolves both in entity order.
MICRODUCK_ACTUATED_JOINT_NAMES = (
    *_LEFT_LEG_JOINT_NAMES,
    *_HEAD_JOINT_NAMES,
    _MOUTH_JOINT_NAME,
    *_RIGHT_LEG_JOINT_NAMES,
)


def align_microduck_reference(
    clip: dict[str, np.ndarray], simulation_joint_names: Sequence[str]
) -> dict[str, np.ndarray]:
    """Return NPZ fields in simulation order, filling the legacy mouth column."""
    names = clip["joint_names"]
    if names.ndim != 1 or names.dtype.kind != "U":
        raise ValueError("MicroDuck reference joint_names must be a 1-D string array")
    source_names = tuple(names.tolist())
    source_set = set(source_names)
    reference_set = set(MICRODUCK_REFERENCE_JOINT_NAMES)
    actuated_set = set(MICRODUCK_ACTUATED_JOINT_NAMES)
    missing = reference_set - source_set
    unknown = source_set - actuated_set
    if len(source_names) != len(source_set) or missing or unknown:
        raise ValueError(
            f"Invalid MicroDuck reference joint names {source_names}: "
            f"missing {sorted(missing)}, unknown {sorted(unknown)}; names must be unique"
        )

    simulation_names = tuple(simulation_joint_names)
    if len(simulation_names) != len(actuated_set) or set(simulation_names) != actuated_set:
        raise ValueError(f"Invalid MicroDuck simulation joint names {simulation_names}")

    simulation_index = {name: index for index, name in enumerate(simulation_names)}
    destination = [simulation_index[name] for name in source_names]
    aligned = {**clip, "joint_names": np.asarray(simulation_names)}
    num_frames = clip["root_pos_w"].shape[0]
    for field, fill in (("joint_pos", _MOUTH_HOME_POS), ("joint_vel", 0.0)):
        values = clip[field]
        if values.shape != (num_frames, len(source_names)):
            raise ValueError(
                f"{field} shape {values.shape} does not match the reference frames and joints"
            )
        reordered = np.full((num_frames, len(simulation_names)), fill, dtype=values.dtype)
        reordered[:, destination] = values
        aligned[field] = reordered
    return aligned

MICRODUCK_ACTION_SCALE = {".*": 1.0}

_ROBOT_DIR: Path = Path(__file__).resolve().parent

#MICRODUCK_WALK_XML: Path = _ROBOT_DIR / "robot_walk.xml"
# Bundled robot for ground-pick, standup, and other ground-contact tasks.
MICRODUCK_GROUNDCONTACT_XML: Path = _ROBOT_DIR / "mjcf/robot_groundcontact.xml"
# Optional full-collision export for protective-fall tasks.
#MICRODUCK_ALLCOLLISIONS_XML: Path = "robot_allcollisions.xml"
# 70mm / 15g ball prop for the BallKick task.
#MICRODUCK_BALL_XML: Path = "ball.xml"
# Roller-skate model adds passive wheel hinges (passive_*wheel).
#MICRODUCK_GROUNDCONTACT_ROLLERS_XML: Path = "robot_groundcontact_rollers.xml"
# Backlash models: every servo joint gets an unactuated passive_<joint>_backlash
# hinge in series (±1° play, 2° total). Exported via
# config_mjcf_{groundcontact,walk}_backlash.json (add_backlash.py post-processor).
#MICRODUCK_GROUNDCONTACT_BACKLASH_XML: Path = "robot_groundcontact_backlash.xml"
#MICRODUCK_WALK_BACKLASH_XML: Path =  "robot_walk_backlash.xml"
#MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML: Path = "robot_groundcontact_rollers_backlash.xml"
#MICRODUCK_ALLCOLLISIONS_BACKLASH_XML: Path = "robot_allcollisions_backlash.xml"


def get_walk_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))


def get_standup_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))


def get_ground_pick_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_XML))


def get_walk_rollers_spec() -> mujoco.MjSpec:
    # NOTE: was loading robot_groundcontact.xml (no wheels) — the roller env
    # silently ran on the wheel-less standup model.
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_ROLLERS_XML))


# XL330 housing meshes: "xl330" up to the 2026-09 export; the 2026-12 final
# export names them by gear type, "xl330_pg" (plastic) / "xl330_mg" (metal).
SERVO_MESH_NAMES = ("xl330", "xl330_pg", "xl330_mg")
SERVO_GEOM_SUFFIX = "_servo_collision"


def name_servo_collision_geoms(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Name every collision geom that is an XL330 housing mesh.

    The onshape-to-robot export leaves collision geoms unnamed (only the two
    foot soles are named by the export config). The protective-fall tasks need a
    contact sensor on the servo housings specifically — a servo hitting the floor
    is the event that strips gears — so this names each housing collision geom
    ``<body>_<k>_servo_collision``. The ``_collision`` suffix puts them under
    FULL_COLLISION (condim 1) like the other named collision geoms.
    """
    counts: dict[str, int] = {}
    for geom in spec.geoms:
        if geom.meshname not in SERVO_MESH_NAMES or (geom.contype == 0 and geom.conaffinity == 0):
            continue
        body = geom.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        geom.name = f"{body}_{k}{SERVO_GEOM_SUFFIX}"
    return spec


def get_allcollisions_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_XML)))


def get_allcollisions_backlash_spec() -> mujoco.MjSpec:
    return name_servo_collision_geoms(mujoco.MjSpec.from_file(str(MICRODUCK_ALLCOLLISIONS_BACKLASH_XML)))


def get_ball_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_BALL_XML))


def get_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_BACKLASH_XML))


def get_walk_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_WALK_BACKLASH_XML))


def get_rollers_backlash_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MICRODUCK_GROUNDCONTACT_ROLLERS_BACKLASH_XML))


HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={
        # Lower body — STAND2 pose: trunk shifted ~5mm forward over the feet so
        # the CoM sits over the ankle axis (was ~5mm behind it at the old HOME,
        # which biased the robot backward and made the standup policy droop its
        # head forward as a counterweight). Leg pitch chain leaned forward:
        # hip_pitch 30°→26.24°, ankle 30°→25.95°, knee 0°→0.28°. Matches the
        # STAND keyframe in scene.xml / scene_walk.xml.
        r".*hip_yaw.*": 0.0,
        r".*left_hip_roll.*": -0.0873,
        r".*right_hip_roll.*": 0.0873,
        r".*left_hip_pitch.*": -0.4579,
        r".*right_hip_pitch.*": 0.4579,
        r".*left_knee.*": -0.0049,
        r".*right_knee.*": 0.0049,
        r".*left_ankle.*": 0.4530,
        r".*right_ankle.*": -0.4530,
        # Head
        r".*neck_pitch.*": 0.3491,
        r".*head_pitch.*": 0.3491,
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
        # Mouth (a policy joint since 2026-12): HOME = 0, the daemon's default
        # (duck-control DEFAULT_POSITION). Anchored: passive_mouth_backlash must
        # not match (BACKLASH_HOME_FRAME pins backlash joints first anyway).
        _MOUTH_JOINT_NAME: _MOUTH_HOME_POS,
    },
    joint_vel={".*": 0.0},
)

# Match the root height of the STAND keyframe when resetting on flat ground.
_GROUNDCONTACT_HOME_FRAME = replace(HOME_FRAME, pos=(0.0, 0.0, 0.12))

# Patch named contacts while preserving the MJCF collision masks.
FULL_COLLISION = GeomCfg(
    geom_names_expr=(".*_collision",),
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

# One BAM group uses the bundled XL330 M6 model and one sampled supply voltage.
_BAM_ACTUATOR_KWARGS = dict(
    motor_name="xl330",
    model="m6",
    target_names_expr=MICRODUCK_ACTUATED_JOINT_NAMES,
    kp_fw=200.0,
    vin_range=(6.5, 8.2),
    vin_min=6.0,
    delay_min_lag=3,
    delay_max_lag=6,
)


def make_bam_actuator_cfg() -> BamActuatorCfg:
    return BamActuatorCfg(**_BAM_ACTUATOR_KWARGS)


def make_microduck_action_cfg(
    *, scale: float | dict[str, float] = 1.0
) -> JointPositionActionCfg:
    return JointPositionActionCfg(
        entity_name="robot", actuator_names=MICRODUCK_ACTUATED_JOINT_NAMES, scale=scale
    )


actuators = make_bam_actuator_cfg()

# The firmware position loop for the backlash model reads through the passive
# hinges. The explicit BAM target names keep these hinges passive.
backlash_actuators = BacklashEncoderBamActuatorCfg(**_BAM_ACTUATOR_KWARGS)

# HOME frame for the backlash model. HOME_FRAME's unanchored patterns
# (e.g. r".*left_hip_roll.*") would also match passive_left_hip_roll_backlash
# and try to initialize it at -0.0873 rad — outside its ±1° range. Pattern
# matching is first-match-wins in declaration order, so the anchored backlash
# rule placed FIRST pins every backlash joint at 0 and the servo joints fall
# through to the normal HOME values.
BACKLASH_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos={r".*_backlash$": 0.0, **HOME_FRAME.joint_pos},
    joint_vel={".*": 0.0},
)

MICRODUCK_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_spec,
    init_state=HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_STANDUP_ROBOT_CFG = EntityCfg(
    spec_fn=get_standup_spec,
    init_state=_GROUNDCONTACT_HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# True full-collision model (every part collides, servo housings named — see
# name_servo_collision_geoms). For tasks where the robot falls onto arbitrary
# parts and the reward must know WHICH part hit: VelStand / protective fall.
MICRODUCK_ALLCOLLISIONS_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_spec,
    init_state=HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_GROUND_PICK_ROBOT_CFG = EntityCfg(
    spec_fn=get_ground_pick_spec,
    init_state=_GROUNDCONTACT_HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Backlash robots: base model + ±1° serial backlash hinge per servo.
# Encoder reads through the backlash (BacklashEncoderBamActuator feedback +
# joint_pos/vel_rel_backlash observations — see tasks/backlash.py).
# Groundcontact variant → VelStand/StandUp backlash tasks (mirrors
# MICRODUCK_STANDUP_ROBOT_CFG); walk variant → Velocity backlash
# tasks (mirrors MICRODUCK_WALK_ROBOT_CFG, keeps backlash-vs-base comparisons
# unconfounded by the collision model).
MICRODUCK_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

MICRODUCK_WALK_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# All-collisions backlash robot → VelStand backlash tasks (mirrors
# MICRODUCK_ALLCOLLISIONS_ROBOT_CFG).
MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_allcollisions_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    geoms=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Roller-skate backlash robot: wheels stay free (passive_*wheel untouched by
# add_backlash.py). collisions=() mirrors MICRODUCK_WALK_ROLLERS_ROBOT_CFG —
# roller wheel collision geoms have no explicit names; XML defaults apply.
MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG = EntityCfg(
    spec_fn=get_rollers_backlash_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(),
    articulation=EntityArticulationInfoCfg(
        actuators=(backlash_actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# Free-floating, non-articulated ball prop for the BallKick task. Position is
# set each episode by the reset_ball_in_front_of_foot event; the init pos here
# only matters for the pristine pre-first-reset state.
MICRODUCK_BALL_CFG = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.3, 0.0, 0.035)),
)

# Roller skate robot: the 4 passive wheel joints (passive_*wheel) have no XML
# actuators; the BAM cfg's joint list excludes them, so the action space covers
# the servo joints. Uses the same BAM actuator as every
# other variant (was a plain XmlActuatorCfg PD — an actuator-physics mismatch
# vs the rest of the family, and joint-friction DR was impossible).
MICRODUCK_WALK_ROLLERS_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_rollers_spec,
    init_state=HOME_FRAME,
    collisions=(),  # roller wheel collision geoms have no explicit names; XML defaults apply
    articulation=EntityArticulationInfoCfg(
        actuators=(actuators,),
        soft_joint_pos_limit_factor=0.9,
    ),
)


def get_microduck_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_ground_pick_spec,
        init_state=deepcopy(_GROUNDCONTACT_HOME_FRAME),
        geoms=(deepcopy(FULL_COLLISION),),
        articulation=EntityArticulationInfoCfg(
            actuators=(make_bam_actuator_cfg(),),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.scene import Scene, SceneCfg
    from mjlab.terrains import TerrainImporterCfg

    SCENE_CFG = SceneCfg(
        terrain=TerrainImporterCfg(terrain_type="plane"),
        entities={"robot": MICRODUCK_WALK_ROBOT_CFG},
    )

    scene = Scene(SCENE_CFG, device="cuda:0")
    viewer.launch(scene.compile())
