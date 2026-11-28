"""
GEODESIC_V5_FLOOR.md: the graded field with a flyability floor and a heading tie-break.

Same observation semantics as `arcmask_pohull_geo4` -- the same three route keys, the same
reward hook, the same mask, metrics and termination -- so this is not a representation
change. What changes is the guidance field the keys report and the potential pays for, and
it changes in the two places where v4's field was measured to mandate something an aircraft
cannot fly:

* **The flyability floor (§2).** v4 priced a gap by its narrowness, up to 2x its length, so
  a 0.0-0.3 NM slot beat any detour under twice as long and the field pointed into it
  forever. An A320 at 150 m/s has a 2.66 NM turn radius; those slots are not flyable at any
  policy. Below `C_FLOOR_NM = 0.5` a cell now leaves the domain outright -- infeasible, not
  expensive -- so gaps narrower than about 1 NM total width close. Where that disconnects
  the goal, the episode takes the existing euclidean fallback and is counted: for a
  scenario whose only route was a razor gap, "segmented" is the honest verdict rather than
  a defect to patch.
* **The heading tie-break (§3).** On the ridge between two route homotopies the
  lookahead-endpoint costs are near-equal, so v4's argmin flipped on sub-pitch position
  changes and the observation alternated sign; ep 670 circled with 17.4 NM of clearance
  because of it. Among directions within one pitch of the minimum, v5 takes the one closest
  to the current heading. Nothing is latched -- flying the chosen direction turns the
  heading toward it, which holds the tie on its own.

Both switches live on `CompetitionEnvArcMaskGeo4` as class attributes and are flipped here,
so the two arms differ by exactly those two values and nothing else. New tag because the
reward field differs (`PLAN.md` §2.3 env-tag discipline): a model trained here must be
evaluated here.
"""
from core.graded_grid import C_FLOOR_NM
from bluesky_gym.envs.competition_env_geodesic4 import CompetitionEnvArcMaskGeo4


class CompetitionEnvArcMaskGeo5(CompetitionEnvArcMaskGeo4):
    """v4's env with v5's two guidance-field fixes on."""

    route_c_floor = C_FLOOR_NM
    route_heading_tiebreak = True
