"""Find the straight lines drawn on a map, so walls snap to them.

A floor plan is drawn with dark lines. ``find_lines`` returns each line as a
segment fitted to its pixels (sub-pixel), and the points a wall end should
snap to: the corners where two lines meet and the free ends of lines.

How:
  1. Dark pixels (Otsu). Strokes up to 4 px thick are kept whole, so a thin
     line gives its centre line; a thicker wall gives its two faces (the side
     a tape measure touches).
  2. Short straight pieces (probabilistic Hough).
  3. Pieces on one line are grouped, longest first: a piece joins the line it
     sits on (no chaining, so two lines drawn 2 px apart stay two lines).
  4. Each line is refitted to its own pixels (weighted, twice), then followed
     past its ends while it stays drawn.
  5. Lines on one line join across a gap only when the gap is drawn: a white
     run longer than a few pixels (a doorway) keeps them apart.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Seg = Tuple[np.ndarray, np.ndarray]  # two end points, float (x, y)

BAND = 1.5           # px: pixels this close to a line belong to it
SAME_ANGLE = 2.0     # deg: pieces closer than this in angle may be one line
PIECE_GAP = 6.0      # px: pieces this close along a line are one line
MAX_BREAK = 3        # px: a drawn line may break for this long (antialiasing)
CORNER_ANGLE = 20.0  # deg: lines meeting at less than this make no corner
CORNER_REACH = 6.0   # px: a corner may lie this far past a line's end


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _length(seg: Seg) -> float:
    return float(np.hypot(*(seg[1] - seg[0])))


def _unit(seg: Seg) -> np.ndarray:
    d = seg[1] - seg[0]
    n = float(np.hypot(*d))
    return d / n if n > 0 else np.array([1.0, 0.0])


def _angle(seg: Seg) -> float:
    d = seg[1] - seg[0]
    return math.degrees(math.atan2(d[1], d[0])) % 180.0


def _same_line(a: Seg, b: Seg, max_gap: float) -> bool:
    """``b`` lies on ``a``'s line (angle, both ends within BAND) and within
    ``max_gap`` of it along the line."""
    ua, ub = _unit(a), _unit(b)
    if abs(float(ua @ ub)) < math.cos(math.radians(SAME_ANGLE)):
        return False
    na = np.array([-ua[1], ua[0]])
    if max(abs(float(na @ (b[0] - a[0]))), abs(float(na @ (b[1] - a[0])))) > BAND:
        return False
    tb = sorted([float(ua @ (b[0] - a[0])), float(ua @ (b[1] - a[0]))])
    return max(tb[0] - _length(a), -tb[1]) <= max_gap


class _Grid:
    """Points bucketed by cell, for "is any point within tol" checks."""

    def __init__(self, tol: float):
        self.tol = tol
        self.cells: Dict[Tuple[int, int], List[np.ndarray]] = {}

    def near(self, p: np.ndarray) -> bool:
        cx, cy = int(p[0] // self.tol), int(p[1] // self.tol)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in self.cells.get((cx + dx, cy + dy), ()):
                    if float(np.hypot(*(p - q))) <= self.tol:
                        return True
        return False

    def add(self, p: np.ndarray) -> None:
        self.cells.setdefault((int(p[0] // self.tol), int(p[1] // self.tol)), []).append(p)


def _dedupe(points: List[np.ndarray], tol: float) -> List[np.ndarray]:
    grid, kept = _Grid(tol), []
    for p in points:
        if not grid.near(p):
            grid.add(p)
            kept.append(p)
    return kept


# ---------------------------------------------------------------------------
# Pixels
# ---------------------------------------------------------------------------

def _masks(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dark, strokes, shade): dark pixels; the pixels lines are fitted to
    (thin strokes whole, thick ones as their faces); darkness 0..1."""
    if gray.mean() < 128:  # light lines on a dark map
        gray = 255 - gray
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    inner = cv2.erode(dark, np.ones((5, 5), np.uint8))
    strokes = cv2.subtract(dark, inner)
    shade = (255.0 - gray.astype(float)) / 255.0 + 1e-3
    return dark, strokes, shade


def _band_pixels(c: np.ndarray, u: np.ndarray, t0: float, t1: float, mask: np.ndarray,
                 band: float = BAND) -> np.ndarray:
    """Pixels of ``mask`` within ``band`` of the line ``c + t u``, t in [t0, t1]."""
    h, w = mask.shape
    n = np.array([-u[1], u[0]])
    t = np.arange(t0, t1 + 0.5, 0.5)
    off = np.arange(-band, band + 0.25, 0.5)
    xy = c + t[:, None, None] * u + off[None, :, None] * n
    ij = np.rint(xy.reshape(-1, 2)).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
    flat = np.unique(ij[ok, 1] * w + ij[ok, 0])
    flat = flat[mask.reshape(-1)[flat] > 0]
    p = np.stack([flat % w, flat // w], axis=1).astype(float)
    return p[np.abs((p - c) @ n) <= band]


def _fit(members: List[Seg], strokes: np.ndarray, shade: np.ndarray) -> Optional[Seg]:
    """One line fitted to the pixels along ``members``: weighted PCA, refitted
    in a narrowing band so it locks onto one drawn line, not two close ones."""
    longest = max(members, key=_length)  # the most reliable piece anchors the fit
    u = _unit(longest)
    c = (longest[0] + longest[1]) / 2.0
    ends = np.array([p for s in members for p in s])
    t = (ends - c) @ u
    t0, t1 = float(t.min()) - 2, float(t.max()) + 2
    for band in (BAND, 1.0, 0.75):
        p = _band_pixels(c, u, t0, t1, strokes, band)
        if len(p) < 5:
            return None
        w = shade[p[:, 1].astype(np.int64), p[:, 0].astype(np.int64)]
        mu = (p * w[:, None]).sum(axis=0) / w.sum()
        cov = ((p - mu) * w[:, None]).T @ (p - mu) / w.sum()
        u2 = np.linalg.eigh(cov)[1][:, 1]
        if float(u2 @ u) < 0:
            u2 = -u2
        tp = (p - mu) @ u2
        c, u, t0, t1 = mu, u2, float(tp.min()), float(tp.max())
    return c + u * t0, c + u * t1


def _extend(seg: Seg, strokes: np.ndarray) -> Seg:
    """Follow the line past each end while it stays drawn (Hough pieces often
    stop short of the true ends)."""
    h, w = strokes.shape
    u = _unit(seg)
    n = np.array([-u[1], u[0]])
    ends = []
    for start, step in ((seg[0], -u), (seg[1], u)):
        last, run, k = start, 0, 1
        while run <= MAX_BREAK:
            p = start + step * k
            drawn = False
            for off in (0.0, -0.5, 0.5):
                x, y = (int(round(v)) for v in p + n * off)
                if 0 <= x < w and 0 <= y < h and strokes[y, x]:
                    drawn = True
                    break
            if drawn:
                last, run = p, 0
            else:
                run += 1
            if not (0 <= p[0] < w and 0 <= p[1] < h):
                break
            k += 1
        ends.append(last)
    return ends[0], ends[1]


def _gap_drawn(a: Seg, b: Seg, dark: np.ndarray) -> bool:
    """True when the stretch between two pieces of one line is drawn, with no
    break longer than MAX_BREAK px."""
    u = _unit(a)
    la = _length(a)
    tb = sorted([float(u @ (b[0] - a[0])), float(u @ (b[1] - a[0]))])
    if tb[0] <= la and tb[1] >= 0:  # overlapping: nothing to bridge
        return True
    t0, t1 = (la, tb[0]) if tb[0] > la else (tb[1], 0.0)
    h, w = dark.shape
    n = np.array([-u[1], u[0]])
    t = np.arange(t0, t1 + 0.5, 1.0)
    off = np.array([0.0, -1.0, 1.0])
    ij = np.rint(a[0] + t[:, None, None] * u + off[None, :, None] * n).astype(np.int64)
    ok = (ij[..., 0] >= 0) & (ij[..., 0] < w) & (ij[..., 1] >= 0) & (ij[..., 1] < h)
    hit = np.zeros(ij.shape[:2], dtype=bool)
    hit[ok] = dark[ij[..., 1][ok], ij[..., 0][ok]] > 0
    run = 0
    for drawn in hit.any(axis=1):
        run = 0 if drawn else run + 1
        if run > MAX_BREAK:
            return False
    return True


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def _group_pieces(pieces: List[Seg]) -> List[List[Seg]]:
    """Longest first, each piece joins the first line it sits on (the line is
    its longest piece, so pieces never chain sideways); else it starts one."""
    bins: Dict[int, List[int]] = {}
    groups: List[List[Seg]] = []
    for piece in sorted(pieces, key=_length, reverse=True):
        k = int(_angle(piece) // SAME_ANGLE)
        n_bins = int(math.ceil(180.0 / SAME_ANGLE))
        home = None
        for kk in (k - 1, k, k + 1):
            for gi in bins.get(kk % n_bins, ()):
                seed = groups[gi][0]
                span = _span(groups[gi], seed)
                if _same_line(span, piece, PIECE_GAP):
                    home = gi
                    break
            if home is not None:
                break
        if home is None:
            bins.setdefault(k % n_bins, []).append(len(groups))
            groups.append([piece])
        else:
            groups[home].append(piece)
    return groups


def _span(group: List[Seg], seed: Seg) -> Seg:
    """The seed's line, stretched over every piece of the group."""
    u = _unit(seed)
    t = [float(u @ (p - seed[0])) for s in group for p in s]
    return seed[0] + u * min(t), seed[0] + u * max(t)


def _angle_bins(segs: List[Seg]) -> Tuple[Dict[int, List[int]], int]:
    n_bins = int(math.ceil(180.0 / SAME_ANGLE))
    bins: Dict[int, List[int]] = {}
    for i, seg in enumerate(segs):
        bins.setdefault(int(_angle(seg) // SAME_ANGLE) % n_bins, []).append(i)
    return bins, n_bins


def _neighbours(seg: Seg, bins: Dict[int, List[int]], n_bins: int) -> List[int]:
    """Indices of segments within about SAME_ANGLE of ``seg``'s angle."""
    k = int(_angle(seg) // SAME_ANGLE)
    out: List[int] = []
    for kk in {(k - 1) % n_bins, k % n_bins, (k + 1) % n_bins}:
        out.extend(bins.get(kk, ()))
    return out


def _join_collinear(lines: List[Seg], dark: np.ndarray, strokes: np.ndarray,
                    shade: np.ndarray) -> List[Seg]:
    """Join lines on one line whose gap is drawn. Each sweep lets every line,
    longest first, take in the lines it joins; sweeps repeat until none join."""
    reach = float(max(dark.shape))
    changed = True
    while changed:
        changed = False
        lines = sorted(lines, key=_length, reverse=True)
        bins, n_bins = _angle_bins(lines)
        used = [False] * len(lines)
        out: List[Seg] = []
        for i, cur in enumerate(lines):
            if used[i]:
                continue
            used[i] = True
            for j in sorted(_neighbours(cur, bins, n_bins)):
                if used[j] or not _same_line(cur, lines[j], reach) or not _gap_drawn(cur, lines[j], dark):
                    continue
                fit = _fit([cur, lines[j]], strokes, shade)
                if fit is not None:
                    cur, used[j], changed = fit, True, True
            out.append(cur)
        lines = out
    return lines


def _support(seg: Seg, strokes: np.ndarray) -> float:
    """Drawn pixels hugging the line (within 0.75 px), per pixel of length."""
    u = _unit(seg)
    return len(_band_pixels(seg[0], u, 0.0, _length(seg), strokes, 0.75)) / max(1.0, _length(seg))


def _drop_doubles(lines: List[Seg], strokes: np.ndarray) -> List[Seg]:
    """Of lines drawn within 2 px of each other (parallel, one inside the
    other's span), keep the best drawn one."""
    ranked = sorted(lines, key=lambda s: _support(s, strokes) * _length(s), reverse=True)
    bins, n_bins = _angle_bins(ranked)
    kept = [False] * len(ranked)
    for i, s in enumerate(ranked):
        double = False
        for j in _neighbours(s, bins, n_bins):
            if not kept[j]:
                continue
            k = ranked[j]
            uk = _unit(k)
            if abs(float(uk @ _unit(s))) < math.cos(math.radians(SAME_ANGLE)):
                continue
            nk = np.array([-uk[1], uk[0]])
            if max(abs(float(nk @ (p - k[0]))) for p in s) > 2.0:
                continue
            t = [float(uk @ (p - k[0])) for p in s]
            if min(t) >= -CORNER_REACH and max(t) <= _length(k) + CORNER_REACH:
                double = True
                break
        kept[i] = not double
    return [s for s, keep in zip(ranked, kept) if keep]


def _corners(segs: List[Seg]) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for i in range(len(segs)):
        a = segs[i]
        ua, la = _unit(a), _length(a)
        for j in range(i + 1, len(segs)):
            b = segs[j]
            ub = _unit(b)
            cross = ua[0] * ub[1] - ua[1] * ub[0]
            if abs(cross) < math.sin(math.radians(CORNER_ANGLE)):
                continue
            d = b[0] - a[0]
            ta = (d[0] * ub[1] - d[1] * ub[0]) / cross
            tb = (d[0] * ua[1] - d[1] * ua[0]) / cross
            if -CORNER_REACH <= ta <= la + CORNER_REACH and -CORNER_REACH <= tb <= _length(b) + CORNER_REACH:
                out.append(a[0] + ua * ta)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def find_lines(gray: np.ndarray) -> Dict[str, List[List[float]]]:
    """Lines drawn on a map image (grayscale): ``lines`` as ``[x1, y1, x2, y2]``
    (longest first) and ``points`` (corners, then free line ends) as ``[x, y]``."""
    h, w = gray.shape[:2]
    dark, strokes, shade = _masks(gray)
    min_len = max(12, int(round(min(h, w) * 0.02)))
    raw = cv2.HoughLinesP(strokes, 1, np.pi / 720, threshold=max(10, min_len // 2),
                          minLineLength=min_len, maxLineGap=MAX_BREAK)
    pieces: List[Seg] = [] if raw is None else [
        (r[0][:2].astype(float), r[0][2:].astype(float)) for r in raw]

    lines = [_extend(fit, strokes) for fit in (_fit(g, strokes, shade) for g in _group_pieces(pieces))
             if fit is not None]
    lines = [_extend(s, strokes) for s in _join_collinear(lines, dark, strokes, shade)]
    lines = _drop_doubles([s for s in lines if _length(s) >= min_len], strokes)
    lines.sort(key=_length, reverse=True)

    corners = _dedupe(_corners(lines), 3.0)
    # A line end just past a corner (lines overshoot by a pixel or two) is the
    # corner: keep only ends away from every corner.
    near_corner = _Grid(CORNER_REACH)
    for c in corners:
        near_corner.add(c)
    free_ends = [e for s in lines for e in s if not near_corner.near(e)]
    points = _dedupe(corners + free_ends, 2.0)

    def r(v: float) -> float:
        return round(float(v), 2)

    return {
        "lines": [[r(a[0]), r(a[1]), r(b[0]), r(b[1])] for a, b in lines],
        "points": [[r(p[0]), r(p[1])] for p in points],
    }
