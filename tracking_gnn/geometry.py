"""Plane geometry on (x, y) tuples: convex hulls and distances to segments."""
import math


def convex_hull(points):
    """Vertices of the convex hull (monotone chain), or None if fewer than 3 or collinear."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return None
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull if len(hull) >= 3 else None


def hull_span(hull, y):
    """(x_min, x_max) of the hull along the horizontal line at y (y inside its range)."""
    xs = []
    for (ax, ay), (bx, by) in zip(hull, hull[1:] + hull[:1]):
        if min(ay, by) <= y <= max(ay, by):
            xs += [ax, bx] if ay == by else [ax + (y - ay) * (bx - ax) / (by - ay)]
    return min(xs), max(xs)


def in_hull(hull, p):
    """True if p is inside the convex hull (vertices from convex_hull)."""
    if hull is None:
        return False
    ys = [v[1] for v in hull]
    if not min(ys) <= p[1] <= max(ys):
        return False
    x_min, x_max = hull_span(hull, p[1])
    return x_min <= p[0] <= x_max


def segment_distance(p, a, b):
    """Distance from point p to the segment a -> b."""
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)
