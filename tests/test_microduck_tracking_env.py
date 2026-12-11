import math
import os

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv

from supermimic.tasks.env_cfgs import (
    gencoord_env_cfg,
)

from supermimic.sim_context import SimContext


@pytest.mark.parametrize(
    "device,num_envs",
    [
        ("cpu", 1),
        ("cpu", 4),
        pytest.param(
            "cuda:0",
            4,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA unavailable",
            ),
        ),
    ],
)
def test_microduck_tracking_env(device, num_envs):

    cfg = gencoord_env_cfg(
        robot_type="microduck"
    )

    cfg.scene.num_envs = num_envs

    # Supply the converted 15-joint motion.
    cfg.commands["motion"].motion_file = (
        os.environ["MICRODUCK_MOTION_FILE"]
    )

    cfg.commands["motion"].sampling_mode = "start"

    env = ManagerBasedRlEnv(
        cfg=cfg,
        device=device,
    )

    try:
        # ==============================
        # 1. Reset
        # ==============================

        obs, info = env.reset()

        assert obs["actor"].shape == (
            num_envs, 51
        )

        assert obs["full_state"].shape == (
            num_envs, 43
        )

        assert obs["goal"].shape == (
            num_envs, 390
        )

        # ==============================
        # 2. Motion command
        # ==============================

        cmd = env.command_manager.get_term(
            "motion"
        )

        assert cmd.motion.joint_pos.shape[-1] == 15

        assert len(cmd.cfg.body_names) == 16

        assert cmd.motion_anchor_body_index == 0

        assert tuple(cmd.motion.fk.joint_names) == (
            tuple(env.scene["robot"].joint_names)
        )

        assert math.isclose(
            cmd.motion.fps * env.step_dt,
            1.0,
            abs_tol=1e-6,
        )

        # ==============================
        # 3. SimContext
        # ==============================

        context = SimContext.from_env(env)

        sim_ctx = context.read(env)
        assert context.output_dim == 21
        assert sim_ctx.shape == (num_envs, 21)

        assert torch.isfinite(sim_ctx).all()

        # ==============================
        # 4. Environment stepping
        # ==============================

        for _ in range(50):

            action = torch.zeros(
                num_envs, 15, device=device
            )

            (
                obs,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            assert reward.shape == (num_envs,)

            assert terminated.shape == (num_envs,)
            assert truncated.shape == (num_envs,)

            assert torch.isfinite(reward).all()

            for key in (
                "actor",
                "full_state",
                "goal",
            ):
                assert torch.isfinite(
                    obs[key]
                ).all()

    finally:
        env.close()