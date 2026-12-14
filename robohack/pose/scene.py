"""Table plane, object 6D poses and free space from one RGB-D frame.

Geometry only (numpy + scipy), so it runs at camera rate on a laptop. Object
segmentation comes either from depth (anything standing above the table) or from
masks supplied by a model (see robohack.cloud); poses are computed the same way.

Object pose convention (in the arm base frame):
  z axis = table normal (up), x axis = the object's long side on the table,
  origin = centre of the object's bounding box. `size_m` = [length, width, height].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from robohack.pose.calib import transform
from robohack.pose.camera import RGBD


@dataclass
class Plane:
    normal: np.ndarray  # unit, pointing up (+z of the base frame)
    d: float            # normal . p + d = 0
    inlier_rms_m: float
    inlier_frac: float

    def height(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.normal + self.d

    def frame(self) -> np.ndarray:
        """4x4 table frame: z = normal, x = base x projected on the table, origin under base origin."""
        z = self.normal
        x = np.array([1.0, 0, 0]) - z[0] * z
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = -self.d * z
        return T


def fit_table(pts: np.ndarray, expected_z: float | None = None, iters: int = 200,
              thresh: float = 0.006, rng: np.random.Generator | None = None,
              horizontal: bool = True) -> Plane:
    """RANSAC plane. horizontal=True: normal within 25 deg of +z (pts in a base frame).
    horizontal=False: largest plane, normal oriented towards the origin (pts in the camera frame)."""
    rng = rng or np.random.default_rng(0)
    p = pts[rng.choice(len(pts), min(len(pts), 6000), replace=False)]
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if horizontal:
            if n[2] < 0:
                n = -n
            if n[2] < np.cos(np.radians(25)):
                continue
        elif n @ a > 0:  # origin (the camera) must be on the positive side
            n = -n
        d = -n @ a
        if expected_z is not None and abs(-d / n[2] - expected_z) > 0.08:
            continue
        cnt = int((np.abs(p @ n + d) < thresh).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None:
        raise RuntimeError("no table plane found")
    # Least-squares refine on all inliers.
    n, d = best
    inl = pts[np.abs(pts @ n + d) < thresh]
    c = inl.mean(0)
    n_new = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    n = n_new if n_new @ n > 0 else -n_new
    d = -n @ c
    r = inl @ n + d
    return Plane(n, float(d), float(np.sqrt((r ** 2).mean())), len(inl) / len(pts))


@dataclass
class Obj:
    id: int
    T_base_obj: np.ndarray
    size_m: np.ndarray
    n_points: int
    bbox_px: list[int]  # x0, y0, x1, y1 in the image
    label: str = "object"
    score: float = 1.0
    seen_by: list[int] | None = None          # indices of the views that saw it
    bbox_by_view: dict[int, list[int]] | None = None

    def as_dict(self, workspace: np.ndarray | None = None) -> dict:
        p, R = self.T_base_obj[:3, 3], self.T_base_obj[:3, :3]
        out = {
            "id": self.id, "label": self.label, "score": round(self.score, 3),
            "pos_m": p.round(4).tolist(),
            "yaw_deg": round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 1),
            "quat_wxyz": _quat(R).round(4).tolist(),
            "size_m": self.size_m.round(4).tolist(),
            "n_points": self.n_points, "bbox_px": self.bbox_px,
            "seen_by": self.seen_by,
        }
        if workspace is not None:
            m = np.minimum(p - workspace[:, 0], workspace[:, 1] - p)
            out["workspace_margin_m"] = m.round(4).tolist()
            out["reachable"] = bool((m[:2] >= 0).all())
        return out


def _quat(R: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def box_pose(pts_base: np.ndarray, plane: Plane, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plane-aligned box around one object's points -> (T_base_obj, size).

    Footprint = minimum-area rectangle of the points projected on the table (exact for
    square and round parts, where principal axes are ill-defined), after trimming the 1 %
    tails along each principal axis to drop depth-edge flyers.
    """
    local = transform(np.linalg.inv(table), pts_base)
    xy = local[:, :2]
    c = xy.mean(0)
    evecs = np.linalg.eigh(np.cov((xy - c).T))[1]
    proj = (xy - c) @ evecs
    lo, hi = np.percentile(proj, [1, 99], axis=0)
    xy = xy[((proj >= lo) & (proj <= hi)).all(1)]
    hull = xy[ConvexHull(xy).vertices] if len(xy) >= 3 else xy
    best = None
    for k in range(len(hull)):
        e = hull[(k + 1) % len(hull)] - hull[k]
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, a.min(), a.max(), b.min(), b.max())
    _, u, v, alo, ahi, blo, bhi = best
    if ahi - alo < bhi - blo:  # x = long side
        u, v, alo, ahi, blo, bhi = v, -u, blo, bhi, -ahi, -alo
    if u[0] < 0:  # resolve the 180 deg ambiguity: long axis points away from the robot
        u, v, alo, ahi, blo, bhi = -u, -v, -ahi, -alo, -bhi, -blo
    h = max(float(np.percentile(local[:, 2], 98)), 0.001)
    centre_xy = u * (alo + ahi) / 2 + v * (blo + bhi) / 2
    T_tab_obj = np.eye(4)
    T_tab_obj[:3, :3] = np.array([[u[0], v[0], 0], [u[1], v[1], 0], [0, 0, 1]])
    T_tab_obj[:3, 3] = [centre_xy[0], centre_xy[1], h / 2]
    return table @ T_tab_obj, np.array([ahi - alo, bhi - blo, h])


@dataclass
class Scene:
    plane: Plane
    table: np.ndarray
    objects: list[Obj]
    occupancy: np.ndarray  # top-down grid on the table, True = something above the table
    seen: np.ndarray       # True = the camera saw bare table in this cell
    grid_origin_xy: np.ndarray  # table-frame xy of cell (0, 0)
    cell_m: float
    labels_px: list[np.ndarray]  # per view: (H, W) int, object id per pixel (0 = none)

    def free_spot(self, footprint_m: float, workspace: np.ndarray | None = None,
                  clearance_m: float = 0.02) -> dict | None:
        """Table point (base frame) with the most room around it for a square footprint."""
        free = self.seen & ~ndimage.binary_dilation(self.occupancy, iterations=max(1, int(clearance_m / self.cell_m)))
        if workspace is not None:
            free &= self._inside(workspace)
        dist = ndimage.distance_transform_edt(free) * self.cell_m
        i, j = np.unravel_index(np.argmax(dist), dist.shape)
        if dist[i, j] < footprint_m / 2:
            return None
        xy = self.grid_origin_xy + (np.array([j, i]) + 0.5) * self.cell_m
        p = (self.table @ np.array([xy[0], xy[1], 0, 1]))[:3]
        return {"pos_m": p.round(4).tolist(), "free_radius_m": round(float(dist[i, j]), 3)}

    def _inside(self, box: np.ndarray) -> np.ndarray:
        h, w = self.occupancy.shape
        jj, ii = np.meshgrid(np.arange(w), np.arange(h))
        xy = self.grid_origin_xy + (np.stack([jj, ii], -1) + 0.5) * self.cell_m
        pts = np.concatenate([xy, np.zeros((h, w, 1))], -1).reshape(-1, 3)
        p = transform(self.table, pts)
        ok = (p[:, 0] >= box[0, 0]) & (p[:, 0] <= box[0, 1]) & (p[:, 1] >= box[1, 0]) & (p[:, 1] <= box[1, 1])
        return ok.reshape(h, w)


@dataclass
class View:
    """One camera's frame and where that camera was (in the output base frame)."""
    frame: RGBD
    T_base_cam: np.ndarray | None
    masks: list[tuple[np.ndarray, str, float]] | None = None  # model masks for this view
    near_clip_m: float = 0.07


def _segment_distance(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def perceive(frame: RGBD, T_base_cam: np.ndarray | None, *, masks=None, near_clip_m: float = 0.07,
             **kw) -> Scene:
    """Single-camera convenience wrapper around perceive_views.

    T_base_cam=None (camera pose unknown, e.g. a saved wrist frame without joints):
    poses are reported in the table frame (origin = point on the table nearest the camera).
    """
    return perceive_views([View(frame, T_base_cam, masks, near_clip_m)], **kw)


def table_level(pts: np.ndarray, lo: float = -0.6, hi: float = 0.4, bin_m: float = 0.01) -> float | None:
    """The most common height among points in a base frame: the table, which fills most of
    every view. Used to tell the plane fit where to look, so no fixed table height is
    assumed (the real station's table is at z ~ 0.00 in the arm base frame)."""
    z = pts[:, 2]
    z = z[(z > lo) & (z < hi)]
    if len(z) < 100:
        return None
    h, e = np.histogram(z, bins=np.arange(lo, hi + bin_m, bin_m))
    i = int(np.argmax(h))
    near = z[(z >= e[i] - bin_m) & (z < e[i + 1] + bin_m)]
    return float(np.median(near))


def perceive_views(views: list[View], *, table_z: float | str | None = "auto",
                   min_height: float = 0.008, max_height: float = 0.40, cell_m: float = 0.005,
                   min_area_m2: float = 6e-4, max_range_m: float = 2.0,
                   exclude: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
                   merge_overlap: float = 0.3) -> Scene:
    """Fuse any number of calibrated RGB-D views into one table, object set and free-space map.

    All views are expressed in the same base frame first, so an object's pose does not
    depend on which camera (or how many) saw it. Objects come from depth (anything standing
    on the table) unless the views carry model masks; masks of the same object from
    different views are merged when their table footprints overlap.
    table_z: expected table height in the base frame, or "auto" (the most common height).
    exclude: segments (a, b, radius) in the base frame whose nearby points are ignored,
    e.g. the arms' links from forward kinematics (see StationCalib.arm_segments).
    """
    pts, vids, pys, pxs, mids = [], [], [], [], []
    mask_meta: list[tuple[str, float]] = []
    for vi, v in enumerate(views):
        P = v.frame.points_camera()
        valid = np.isfinite(P[..., 2]) & (P[..., 2] > v.near_clip_m) & (P[..., 2] < max_range_m)
        vy, vx = np.nonzero(valid)
        Pc = P[vy, vx]
        T = v.T_base_cam
        if T is None:
            if len(views) > 1:
                raise ValueError("every view needs T_base_cam when fusing several cameras")
            T = np.linalg.inv(fit_table(Pc, horizontal=False).frame())
            table_z = 0.0
        mid = np.full(len(vy), -1, np.int32)
        for m, label, score in v.masks or []:
            sel = m[vy, vx] & (mid < 0)
            mid[sel] = len(mask_meta)
            mask_meta.append((label, score))
        pts.append(transform(T, Pc))
        vids.append(np.full(len(vy), vi, np.int16))
        pys.append(vy)
        pxs.append(vx)
        mids.append(mid)
    Pb, vid, py, px, mid = (np.concatenate(a) for a in (pts, vids, pys, pxs, mids))
    if exclude:
        keep = np.ones(len(Pb), bool)
        for a, b, r in exclude:
            keep &= _segment_distance(Pb, a, b) > r
        Pb, vid, py, px, mid = Pb[keep], vid[keep], py[keep], px[keep], mid[keep]

    if table_z == "auto":
        table_z = table_level(Pb)
    plane = fit_table(Pb, expected_z=table_z)
    table = plane.frame()
    L = transform(np.linalg.inv(table), Pb)  # table-local: xy on the table, z = height above it
    origin = np.floor(L[:, :2].min(0) / cell_m) * cell_m
    shape = (np.ceil((L[:, :2].max(0) - origin) / cell_m).astype(int) + 1)[::-1]
    ij = ((L[:, :2] - origin) / cell_m).astype(int)
    above = (L[:, 2] > min_height) & (L[:, 2] < max_height)
    on_table = np.abs(L[:, 2]) <= min_height

    occ = np.zeros(shape, bool)
    occ[ij[above, 1], ij[above, 0]] = True
    occ = ndimage.binary_opening(occ)  # drop single-cell speckle
    seen = np.zeros(shape, bool)
    seen[ij[on_table, 1], ij[on_table, 0]] = True
    seen = ndimage.binary_closing(seen, iterations=2) & ~occ

    groups: list[tuple[np.ndarray, str, float]] = []
    if not mask_meta:
        comp, n = ndimage.label(ndimage.binary_closing(occ, iterations=2))
        lab = np.where(above, comp[ij[:, 1], ij[:, 0]], 0)  # each point takes its cell's component
        order = np.argsort(lab, kind="stable")
        bounds = np.searchsorted(lab[order], np.arange(1, n + 2))
        groups = [(order[bounds[k]:bounds[k + 1]], "object", 1.0) for k in range(n)]
    else:
        # A model mask is trusted as-is (thin parts barely rise above the table); only
        # points far off the table are dropped. Same-label masks whose footprints overlap
        # are the same object seen from different cameras.
        ok = (L[:, 2] > -min_height) & (L[:, 2] < max_height) & (mid >= 0)
        cells = {k: set() for k in range(len(mask_meta))}
        for k, c in zip(mid[ok], (ij[ok, 1] * shape[1] + ij[ok, 0])):
            cells[k].add(int(c))
        parent = list(range(len(mask_meta)))

        def root(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for a in range(len(mask_meta)):
            for b in range(a + 1, len(mask_meta)):
                if mask_meta[a][0] != mask_meta[b][0] or not cells[a] or not cells[b]:
                    continue
                if len(cells[a] & cells[b]) / min(len(cells[a]), len(cells[b])) > merge_overlap:
                    parent[root(b)] = root(a)
        for r in sorted({root(k) for k in range(len(mask_meta))}):
            members = [k for k in range(len(mask_meta)) if root(k) == r]
            idx = np.nonzero(ok & np.isin(mid, members))[0]
            groups.append((idx, mask_meta[r][0], max(mask_meta[k][1] for k in members)))

    labels_px = [np.zeros(v.frame.depth_m.shape, np.int32) for v in views]
    objects: list[Obj] = []
    for idx, label, score in groups:
        if len(idx) < 30:
            continue
        T, size = box_pose(Pb[idx], plane, table)
        if size[0] * size[1] < min_area_m2:
            continue
        oid = len(objects) + 1
        seen_by = sorted({int(v) for v in vid[idx]})
        bbox = {}
        for v in seen_by:
            s_ = idx[vid[idx] == v]
            labels_px[v][py[s_], px[s_]] = oid
            bbox[v] = [int(px[s_].min()), int(py[s_].min()), int(px[s_].max()), int(py[s_].max())]
        objects.append(Obj(oid, T, size, len(idx), bbox[seen_by[0]], label, score, seen_by, bbox))
    return Scene(plane, table, objects, occ, seen, origin, cell_m, labels_px)
