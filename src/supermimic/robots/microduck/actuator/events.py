from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields

from .friction_dr_bam import FrictionDRBamActuator


@requires_model_fields(
    "dof_frictionloss",
    "dof_damping",
)
def expand_bam_friction_fields(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
):
    """Allocate per-world model fields required by BAM."""
    pass


def randomize_bam_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
):
    """Randomize BAM friction per environment."""

    if env_ids is None:
        env_ids = torch.arange(
            env.num_envs,
            device=env.device,
            dtype=torch.long,
        )
    else:
        env_ids = env_ids.to(
            device=env.device,
            dtype=torch.long,
        )

    asset = env.scene[asset_cfg.name]

    lo, hi = scale_range

    if not 0.0 < lo <= hi:
        raise ValueError(
            f"Invalid friction range: {scale_range}"
        )

    for actuator in asset.actuators:

        if not isinstance(
            actuator,
            FrictionDRBamActuator,
        ):
            continue

        # Restore nominal friction scale.
        actuator.reset_friction_scale(env_ids)

        # Sample one scalar for each environment.
        samples = torch.empty(
            (len(env_ids), 1),
            device=env.device,
        ).uniform_(lo, hi)

        # Apply the new friction scale.
        actuator.set_friction_scale(
            env_ids,
            samples,
        )