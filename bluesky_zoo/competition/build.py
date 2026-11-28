"""
``MA_PORT_ORDER.md`` §2.2 / §3.4: the one place a multi-agent competition env is built.

``PLAN.md``'s env-tag discipline says the realized environment -- class *and* every
geometry, mask and observation switch -- is named by a single tag, and that the trainer
and the eval harness must construct through the same dispatcher. Until now
``train_zoo_sac.py`` built its env inline and ``eval_zoo_model.py`` built a different
one inline, so eval parity was a convention rather than a structural property. It is
structural here: both call ``build_zoo_env``.

``describe_zoo_env`` renders the realized configuration for the trainer's startup line,
so a run's log records what it actually trained on rather than what its tag suggests --
the gap ``ALGO_PPO_GEO6.md`` closed on the single-agent side.
"""

#: Tags in dependency order. ``ma_base`` is the unshaped scoring env the eval harness
#: has always used (metrics are reward-independent, so it was safe to score a shaped
#: policy on it); ``ma_shaped`` is the trained anchor; the middle two are the port.
#: The last three are ``MA_MASK_RECIP_ORDER.md``'s traffic-mask variants: one mask
#: change each, everything else ``ma_arcmask_pohull_geo6`` verbatim.
#: ``ma_arcmask_pohull_geo6_central`` is ``MA_GRAPH_CRITIC_ORDER.md`` §1.1: the geo6 env
#: with a ``_global`` joint-state key appended to every agent's observation. The actor
#: never reads it; only the centralised graph critic does.
ZOO_ENV_TAGS = ("ma_base", "ma_shaped", "ma_arcmask_pohull", "ma_arcmask_pohull_geo6",
                "ma_arcmask_pohull_geo6_wedge", "ma_arcmask_pohull_geo6_row",
                "ma_arcmask_pohull_geo6_wr", "ma_arcmask_pohull_geo6_central")


def build_zoo_env(tag, n_agents=10, n_obstacles=5, progress_weight=1.0,
                  intrusion_scale=1.0, restricted_scale=1.0, sector_exit_scale=1.0,
                  d_heading=45.0, action_frequency=10, shield_margin_nm=None,
                  render_mode=None, **kwargs):
    """Construct one multi-agent competition env by tag.

    Every switch that distinguishes a tag is restated explicitly in its own branch
    rather than shared through a membership test. That is deliberate and is the
    single-agent builder's lesson: a tag whose geometry is set by
    ``tag in (...)`` elsewhere in the function silently trains the wrong env when a
    new tag is added and the membership test is not updated, and the trainer's startup
    line -- which prints af/d_heading/margin, not the switches -- cannot show it.
    """
    sp = dict(intrusion_penalty=-1.0 * intrusion_scale,
              restricted_area_penalty=-1.0 * restricted_scale,
              sector_exit_penalty=-1.0 * sector_exit_scale)
    mdp = dict(d_heading=d_heading, action_frequency=action_frequency)
    common = dict(render_mode=render_mode, n_agents=n_agents, n_obstacles=n_obstacles,
                  progress_weight=progress_weight, **sp, **mdp, **kwargs)
    # Default None keeps CompetitionZooEnvArcMask's auto-formula
    # max(1.0, 1.5*v*af/1852), which is action_frequency-dependent -- so varying
    # --action-frequency silently varies the margin too. Pin it to isolate af.
    margin_kw = {} if shield_margin_nm is None else dict(shield_margin_nm=shield_margin_nm)

    if tag == "ma_base":
        # No shaping. `progress_weight` has no meaning here and is dropped rather than
        # forwarded into a constructor that would reject it.
        from bluesky_zoo.competition.competition import CompetitionZooEnv
        common.pop("progress_weight")
        return CompetitionZooEnv(**common)
    if tag == "ma_shaped":
        from bluesky_zoo.competition.competition_shaped import CompetitionZooEnvShaped
        return CompetitionZooEnvShaped(**common)
    if tag == "ma_arcmask_pohull":
        # The arc-mask without the geodesic potential: per-obstacle hulls, traffic mask
        # on, all-or-nothing yield. Present as the one-variable control for the geo tag,
        # not as a training target of its own.
        from bluesky_zoo.competition.competition_arcmask import CompetitionZooEnvArcMask
        return CompetitionZooEnvArcMask(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            **common, **margin_kw)
    if tag == "ma_arcmask_pohull_geo6":
        from bluesky_zoo.competition.competition_geo import CompetitionZooEnvArcMaskGeo6
        return CompetitionZooEnvArcMaskGeo6(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            **common, **margin_kw)
    # MA_MASK_RECIP_ORDER.md §1, arms B/C/D. Each restates every switch rather than
    # deriving from the tag above, per this builder's own no-membership-test rule:
    # the only differences from `ma_arcmask_pohull_geo6` are the two named here.
    if tag == "ma_arcmask_pohull_geo6_wedge":
        from bluesky_zoo.competition.competition_geo import CompetitionZooEnvArcMaskGeo6
        from core.safety_filter import WEDGE_OFFSETS_DEG
        return CompetitionZooEnvArcMaskGeo6(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            traffic_wedge_deg=WEDGE_OFFSETS_DEG, traffic_row=False,
            **common, **margin_kw)
    if tag == "ma_arcmask_pohull_geo6_row":
        from bluesky_zoo.competition.competition_geo import CompetitionZooEnvArcMaskGeo6
        return CompetitionZooEnvArcMaskGeo6(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            traffic_wedge_deg=None, traffic_row=True,
            **common, **margin_kw)
    if tag == "ma_arcmask_pohull_geo6_wr":
        from bluesky_zoo.competition.competition_geo import CompetitionZooEnvArcMaskGeo6
        from core.safety_filter import WEDGE_OFFSETS_DEG
        return CompetitionZooEnvArcMaskGeo6(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            traffic_wedge_deg=WEDGE_OFFSETS_DEG, traffic_row=True,
            **common, **margin_kw)
    # MA_GRAPH_CRITIC_ORDER.md §1.1. The only difference from `ma_arcmask_pohull_geo6`
    # is the class -- a subclass whose sole override appends `_global` to the observation
    # -- and every switch is restated here rather than derived, per this builder's rule.
    if tag == "ma_arcmask_pohull_geo6_central":
        from bluesky_zoo.competition.competition_geo_central import (
            CompetitionZooEnvArcMaskGeoCentral)
        return CompetitionZooEnvArcMaskGeoCentral(
            traffic_mask=True, per_obstacle_hulls=True, graded_yield=False,
            **common, **margin_kw)
    raise ValueError(f"unknown zoo env tag {tag!r}; known: {list(ZOO_ENV_TAGS)}")


def describe_zoo_env(tag, env):
    """One-line description of the *realized* env, for the trainer's startup line."""
    bits = [f"tag={tag}", f"class={type(env).__name__}",
            f"n_agents={env.n_agents}", f"n_obstacles={env.n_obstacles}",
            f"d_heading={env.d_heading}", f"action_frequency={env.action_frequency}",
            f"progress_weight={getattr(env, 'progress_weight', None)}",
            f"intrusion_penalty={env.intrusion_penalty}",
            f"restricted_area_penalty={env.restricted_area_penalty}",
            f"sector_exit_penalty={env.sector_exit_penalty}",
            f"reach_reward={env.reach_reward}"]
    # `central` marks the joint-state tag; absent (not False) on every other class, so a
    # tag that failed to construct the central subclass cannot print it.
    if hasattr(env, "central"):
        bits.append(f"central={env.central}")
    for attr in ("traffic_mask", "per_obstacle_hulls", "graded_yield",
                 "traffic_wedge_deg", "traffic_row",
                 "shield_margin_nm", "shield_correction_penalty"):
        if hasattr(env, attr):
            bits.append(f"{attr}={getattr(env, attr)}")
    for attr in ("route_c_floor", "route_heading_tiebreak", "route_never_empty"):
        if hasattr(env, attr):
            bits.append(f"{attr}={getattr(env, attr)}")
    space = env.observation_space(env.possible_agents[0])
    bits.append(f"obs_keys={len(space.spaces)}")
    bits.append(f"intruder_slots={space['x_r'].shape[0]}")
    return " ".join(bits)
