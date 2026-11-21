"""The press and beating it, from player positions with the team on the ball attacking +x:
  pressing unit  (pressing_unit) the opponents within UNIT_MARGIN_M of halfway or deeper
                 into the team's half, except the goalkeeper and the back line (within
                 BACK_LINE_M of their deepest outfield player: in a high block the back line
                 pushes up to halfway, and getting past it is beating the defence, not the
                 press)
  past it        (classify) a spot is
                   through  goal-side of the unit's convex hull: x beyond the hull's back
                            edge at its y
                   around   the same, wide of the hull: x beyond the back edge at the hull's
                            nearest y
                   past     with fewer than 3 unit players (no hull): goal-side of the
                            deepest of them
                   pocket   inside the hull, with no opponent within POCKET_M
  play on        (onward) an accessible forward or sideways pass (a teammate at most
                 OUTLET_BACK_M behind him, or further back but inside the unit's hull, at
                 most OUTLET_MAX_M away, the lane clear by OUTLET_LANE_M, the teammate
                 OUTLET_OPEN_M free), or space to run (no opponent within RUN_CLEAR_M in a
                 RUN_CONE_DEG cone ahead, none within RUN_TIGHT_M)
"""
import math

from tracking_gnn import geometry

UNIT_MARGIN_M = 2.0         # opponents this far past halfway (or deeper in the team's half) press
BACK_LINE_M = 6.0           # opponents this close to their deepest outfield player are the back line
POCKET_M = 5.0              # a spot inside the hull with no opponent this close is a pocket
OUTLET_BACK_M = 2.0         # an onward pass may go at most this far backwards (forward or sideways)
OUTLET_MAX_M = 35.0         # ... and at most this far
OUTLET_LANE_M = 3.0         # ... through a lane this clear (_lane_clear)
LANE_TRIM_M = 2.0           # the lane is the pass minus this much at each end
OUTLET_OPEN_M = 3.0         # ... to a teammate with no opponent this close
RUN_CONE_DEG = 60.0         # space to run: no opponent within RUN_CLEAR_M in this cone ahead of him
RUN_CLEAR_M = 7.0
RUN_TIGHT_M = 3.0           # ... and none this close in any direction


# --- the press ------------------------------------------------------------------------
def classify(spot, unit_xy, opp_xy):
    """('through' | 'around' | 'past', None) if `spot` is goal-side of the unit,
    (None, 'pocket') if it is in a free pocket inside the hull, else (None, None)."""
    hull = geometry.convex_hull(unit_xy)
    x, y = spot
    if hull is None:
        return ("past", None) if x > max(u[0] for u in unit_xy) else (None, None)
    ys = [v[1] for v in hull]
    lo, hi = min(ys), max(ys)
    x_min, x_max = geometry.hull_span(hull, min(max(y, lo), hi))
    if x > x_max:
        return ("through" if lo <= y <= hi else "around"), None
    if lo <= y <= hi and x >= x_min and all(math.hypot(ox - x, oy - y) > POCKET_M for ox, oy in opp_xy):
        return None, "pocket"
    return None, None


def pressing_unit(fr, s, team, team_of, keepers):
    """Sorted ids of the pressing unit in tracking frame `fr` ({player: (x, y)}, raw
    coordinates; s = -1 flips them so `team` attacks +x): opponents within UNIT_MARGIN_M
    of halfway or deeper into team's half, minus the goalkeeper and the back line."""
    outfield = {p: s * x for p, (x, _) in fr.items() if team_of.get(p) not in (None, team) and p not in keepers}
    back = max(outfield.values(), default=0.0) - BACK_LINE_M
    return tuple(sorted(p for p, x in outfield.items() if x < min(UNIT_MARGIN_M, back)))


def _lane_clear(passer, mate, opp_xy):
    """Whether every opponent is at least OUTLET_LANE_M from the pass passer -> mate,
    trimmed by LANE_TRIM_M at each end (just its midpoint if too short to trim)."""
    d = math.hypot(mate[0] - passer[0], mate[1] - passer[1])
    if d <= 2 * LANE_TRIM_M:
        a = b = ((passer[0] + mate[0]) / 2, (passer[1] + mate[1]) / 2)
    else:
        k = LANE_TRIM_M / d
        a = (passer[0] + k * (mate[0] - passer[0]), passer[1] + k * (mate[1] - passer[1]))
        b = (mate[0] - k * (mate[0] - passer[0]), mate[1] - k * (mate[1] - passer[1]))
    return all(geometry.segment_distance(o, a, b) >= OUTLET_LANE_M for o in opp_xy)


def onward(spot, mates_xy, opp_xy, unit_xy=()):
    """How the player at `spot` can play on: 'pass' (an accessible forward or sideways
    pass, or a backward one to a teammate inside the unit's hull), 'run' (space to run
    into ahead of him), 'both' or None."""
    x, y = spot
    hull = geometry.convex_hull(list(unit_xy))
    run = True
    for ox, oy in opp_xy:
        d = math.hypot(ox - x, oy - y)
        if d <= RUN_TIGHT_M or (d <= RUN_CLEAR_M and ox > x
                                and math.degrees(math.atan2(abs(oy - y), ox - x)) <= RUN_CONE_DEG):
            run = False
            break
    passing = any((mx >= x - OUTLET_BACK_M or geometry.in_hull(hull, (mx, my))) and 0 < math.hypot(mx - x, my - y) <= OUTLET_MAX_M
                  and _lane_clear(spot, (mx, my), opp_xy)
                  and all(math.hypot(ox - mx, oy - my) >= OUTLET_OPEN_M for ox, oy in opp_xy) for mx, my in mates_xy)
    return "both" if run and passing else "run" if run else "pass" if passing else None
