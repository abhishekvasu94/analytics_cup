"""The out-of-possession (oop) structure and getting past it, from player positions with the team on
the ball attacking +x:
  oop block      (oop_block) every outfield player of the out-of-possession team
  past it        (classify) a spot is past the oop block if it is
                   inside   inside the block's convex hull and at least inside_beyond_m beyond its
                            front line (the x of the most attacking oop player)
                   outside  outside the hull and at least outside_beyond_m beyond the front line
"""
from tracking_gnn import geometry


# --- the oop block ----------------------------------------------------------------------
def classify(spot, oop_block_xy, inside_beyond_m=2.0, outside_beyond_m=10.0):
    """How `spot` is past the oop block: 'inside' (inside the block's convex hull and at least
    inside_beyond_m beyond its front line), 'outside' (outside the hull and at least
    outside_beyond_m beyond the front line), or None. The front line is the x of the most
    attacking oop player (the smallest x).

    All positions are (x, y) in metres, normalised so the team on the ball attacks +x.

    Arguments:
      spot              the position being judged (e.g. the carrier's, or a teammate's)
      oop_block_xy      the positions of the oop block's players (see oop_block); their
                        convex hull is the shape of the block
      inside_beyond_m   a spot inside the hull is past the block this far beyond the front line
      outside_beyond_m  a spot outside the hull is past the block this far beyond the front line

    The two defaults agree best with SkillCorner's first-line-break labels on the passing
    options of the 20 opendata matches.
    """
    beyond_front_line = spot[0] - min(x for x, _ in oop_block_xy)
    if geometry.in_hull(geometry.convex_hull(oop_block_xy), spot):
        return "inside" if beyond_front_line >= inside_beyond_m else None
    return "outside" if beyond_front_line >= outside_beyond_m else None


def oop_block(fr, team, team_of, keepers):
    """Sorted ids of every outfield player of the team out of possession (all but its
    goalkeeper).

    Arguments:
      fr       {player_id: (x, y)} for every player in the frame, in metres, normalised so
               `team` attacks +x
      team     the id of the team on the ball
      team_of  {player_id: team_id}; players missing from it are ignored
      keepers  the goalkeepers' player ids
    """
    return tuple(sorted(p for p in fr if team_of.get(p) not in (None, team) and p not in keepers))
