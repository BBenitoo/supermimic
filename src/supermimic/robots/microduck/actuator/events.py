from mjlab.managers.event_manager import requires_model_fields


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(env, env_ids):
    """Allocate per-world model fields required by BAM."""
    pass