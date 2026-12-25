"""PiPER 左臂真实碰撞网格（含腕部 D435 相机与支架）与工作台固定障碍 + 实时 RGB-D 点云避障检查。

网格来源：models/piper/Collision/*.obj 与 models/piper/wrist_camera_points.npy（与 piper-coffee 同源）。
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import MODELS_DIR
from .config import BenchConfig
from .kinematics import PiperKinematics

COLLISION_DIR = MODELS_DIR / "piper" / "Collision"
WRIST_CAM_PTS_PATH = MODELS_DIR / "piper" / "wrist_camera_points.npy"
FINGER_ORIGIN_Z = 0.13803
LINKS = ("link1", "link2", "link3", "link4", "link5", "link6")
MOUNT_BOX = ((-0.10, -0.03, 0.0), (-0.03, 0.03, 0.06))
CAMERA_BOX = ((-0.0125, -0.0125, -0.021), (0.0775, 0.0125, 0.004))
TOP_CAMERA_LO_M, TOP_CAMERA_HI_M = np.array([0.03, 0.06, 0.03]), np.array([0.015, 0.06, 0.03])
BOARD_EDGE_M = 0.03          # 木板比抓取范围大出来的边
FINGER_BOARD_GAP_M = -0.0015  # 手指最多可以轻压板面这么多（普通物体留 3 mm，只有薄片才贴着板面抓）
BODY_BOARD_GAP_M = 0.006     # 掌面、腕部相机、连杆离板面最少留多少
FINGER_OBSTACLE_GAP_M = 0.008
TIGHT_FINGER_M, TIGHT_BODY_M = 0.0025, 0.006     # 伸进挤在一起的东西中间时，手指、手掌和相机最少留多少
FAR_M = 0.06
CLOSE_M = 0.03               # 细查路线时，距离只精确算到这么远：要求的都比这小
CARRIED_GAP_M = 0.008        # 夹着的物体离障碍点云最少留多少


@functools.cache
def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for row in path.read_text(encoding="utf-8").splitlines():
        if row.startswith("v "):
            verts.append([float(x) for x in row.split()[1:4]])
        elif row.startswith("f "):
            c = [int(x.split("/")[0]) - 1 for x in row.split()[1:]]
            faces += [(c[0], c[k], c[k + 1]) for k in range(1, len(c) - 1)]
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _spread(path: Path, n: int, seed: int) -> np.ndarray:
    v, f = _read_obj(path)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    st = rng.random((n, 2))
    st = np.where(st.sum(1, keepdims=True) > 1.0, 1.0 - st, st)
    return a[pick] + st[:, :1] * (b - a)[pick] + st[:, 1:] * (c - a)[pick]


@functools.cache
def _surface(name: str, spacing: float) -> np.ndarray:
    path = COLLISION_DIR / f"{name}_acd.obj"
    v, f = _read_obj(path)
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2.0
    pts = np.concatenate([v, _spread(path, int(np.ceil(2.2 * area / spacing**2)), 7)])
    _, first = np.unique(np.round(pts / (spacing * 0.6)).astype(int), axis=0, return_index=True)
    return pts[first]


def _box_points(low: tuple[float, float, float], high: tuple[float, float, float], n: int = 4) -> np.ndarray:
    axes = [np.linspace(a, b, n) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid[np.any((grid == np.array(low)) | (grid == np.array(high)), axis=1)]


def _tree_gap(tree: cKDTree, points: np.ndarray) -> float:
    """点集到点云的最小距离，最多算到 6 cm（再远都一样安全，不设上限的话查询慢几十倍）。"""
    return min(FAR_M, float(tree.query(points, distance_upper_bound=FAR_M)[0].min()))


def _placed(T: np.ndarray, local: np.ndarray) -> np.ndarray:
    """N 个位姿 (N, 4, 4) 下的 M 个点 (3, N, M)。x、y、z 分开放，逐项算比 (N, M, 3) 快几倍；下面成批算的都是这种摆法。"""
    return np.matmul(T[:, :3, :3], local.T).transpose(1, 0, 2) + T[:, :3, 3].T[:, :, None]


def _box_gaps(p: np.ndarray, span: tuple[np.ndarray, np.ndarray], low: np.ndarray, high: np.ndarray, need: np.ndarray | float) -> np.ndarray:
    """p (3, N, M)：每组 M 个点离一个盒子多远 (N,)。span 是每组点的外包盒：先按它算，已经够 need 这么远的就不再逐点算。"""
    gap = np.linalg.norm(np.maximum(np.maximum(low[:, None] - span[1], span[0] - high[:, None]), 0.0), axis=0)
    ask = np.flatnonzero(gap < need)
    if len(ask):
        far = 0.0
        for v, a, b in zip(p, low, high):
            v = v[ask]
            far = far + np.maximum(np.maximum(a - v, v - b), 0.0) ** 2
        gap[ask] = np.sqrt(far.min(1))
    return gap


@functools.cache
def _gripper_pts() -> np.ndarray:
    return _surface("gripper_base_v100", 0.008)


@functools.cache
def _finger_pts(opening_mm: int) -> tuple[np.ndarray, np.ndarray]:
    """完全对齐 piper-coffee/coffee/arm/shape.py 的 link7/link8 手指碰撞网格变换。"""
    half = np.array([0.0, 0.0, float(opening_mm) * 0.0005], dtype=np.float64)
    stand = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    flip = np.diag([-1.0, -1.0, 1.0])
    left = (flip @ stand @ (_surface("link8", 0.007) + half).T).T + np.array([0.0, 0.0, FINGER_ORIGIN_Z])
    right = (stand @ (_surface("link7", 0.007) + half).T).T + np.array([0.0, 0.0, FINGER_ORIGIN_Z])
    return left, right


@functools.cache
def _hand_parts() -> dict[str, np.ndarray]:
    """手的几部分在 link6 坐标系里稀疏一些的表面点；手指按完全合上时给，相机是朝 -x 的一侧。"""
    cam = np.concatenate([np.load(WRIST_CAM_PTS_PATH).astype(np.float64)[::12], _box_points(*MOUNT_BOX, n=3)])
    body = np.concatenate([_gripper_pts()[::4], cam])
    out = {"camera_neg": body, "camera_pos": body * [-1.0, -1.0, 1.0]}
    for name, shut, wide in zip(("finger_l", "finger_r"), _finger_pts(0), _finger_pts(100)):
        out[name], out[name + "_way"] = shut[::2], np.sign((wide - shut).mean(0)[1])
    return out


def hand_points(R: np.ndarray, origin: np.ndarray, part: str, opening: np.ndarray | None = None) -> np.ndarray:
    """很多个 link6 位姿 (N, 3, 3)、(N, 3) 下手的表面点 (3, N, M)。part: fingers（要给 opening）、camera_neg / camera_pos（手掌和相机）。"""
    own, T = _hand_parts(), np.concatenate([R, origin[:, :, None]], axis=2)
    if part != "fingers":
        return _placed(T, own[part])
    out = []
    for f in ("finger_l", "finger_r"):
        T[:, :, 3] = origin + own[f + "_way"] * 0.5 * opening[:, None] * R[:, :, 1]
        out.append(_placed(T, own[f]))
    return np.concatenate(out, axis=2)


class DistanceField:
    """一块空间里到障碍点云的距离，做成格子：查表很快，一次能查几百万个点。只用来粗筛，最后都要用 check_states 细查。"""

    def __init__(self, points: np.ndarray, low: np.ndarray, high: np.ndarray, cell: float = 0.006) -> None:
        self.low, self.cell = np.asarray(low, dtype=np.float64), cell
        self.shape = np.ceil((np.asarray(high) - self.low) / cell).astype(int) + 1
        ij = np.round((points - self.low) / cell).astype(int)
        ij = ij[np.all((ij >= 0) & (ij < self.shape), axis=1)]
        free = np.ones(self.shape, dtype=bool)
        free[tuple(ij.T)] = False
        self.dist = (distance_transform_edt(free) * cell).astype(np.float32) if len(ij) else np.full(self.shape, FAR_M, dtype=np.float32)
        for axis in range(3):                  # 最外面一层离障碍都很远，格子外面的点查到的就是它
            self.dist[(slice(None),) * axis + ([0, -1],)] = FAR_M
        self._flat = self.dist.ravel()

    def __call__(self, p: np.ndarray) -> np.ndarray:
        """p (3, ...)：x、y、z 分开放。"""
        at = 0.0
        for v, low, n in zip(p, self.low, self.shape):
            k = np.rint((v - low) / self.cell)
            at = at * n + np.clip(k, 0, n - 1, out=k)
        return self._flat[at.astype(np.int64)]


def close_to(points: np.ndarray, p: np.ndarray, reach_m: float) -> np.ndarray:
    """p (N, 3) 里哪些点离 points 不到 reach_m。先查格子，拿不准的才精确算。"""
    out = np.zeros(len(p), dtype=bool)
    if not len(points) or not len(p):
        return out
    lo, hi = points.min(0) - reach_m, points.max(0) + reach_m
    idx = np.flatnonzero(np.all((p > lo) & (p < hi), axis=1))
    field = DistanceField(points, lo - 0.01, hi + 0.01, 0.008)
    rough, miss = field(p[idx].T), 1.75 * field.cell
    out[idx[rough < reach_m - miss]] = True
    ask = idx[np.abs(rough - reach_m) <= miss]
    out[ask] = cKDTree(points).query(p[ask], distance_upper_bound=reach_m)[0] < reach_m
    return out


def cells_of(p: np.ndarray, cell: float) -> np.ndarray:
    """每个点落在哪个小格子里，格子编成从 0 开始的号。"""
    k = np.floor(p / cell).astype(np.int64)
    k -= k.min(0) if len(k) else 0
    size = k.max(0) + 1 if len(k) else np.ones(3, dtype=np.int64)
    return (k[:, 0] * size[1] + k[:, 1]) * size[2] + k[:, 2]


def one_per_cell(p: np.ndarray, cell: float) -> np.ndarray:
    """每个小格子里只留第一个点，返回留下的点的序号。"""
    return np.unique(cells_of(p, cell), return_index=True)[1]


class Cloud:
    """障碍点云。先查格子，再只对有可能最近的那些点精确求距离：结果和逐点查一样，快十几倍。"""

    def __init__(self, points: np.ndarray) -> None:
        self.points = np.asarray(points, dtype=np.float64)
        self.tree = cKDTree(self.points) if len(self.points) >= 10 else None
        if self.tree is not None:
            edge = FAR_M + 0.012            # 离这块范围比这还远的点，到点云的距离一定超过 FAR_M
            self.field = DistanceField(self.points, self.points.min(0) - edge, self.points.max(0) + edge)
            self.miss = 1.75 * self.field.cell      # 格子里的距离最多差这么多（查的点和障碍点各取整一次）

    def rough(self, p: np.ndarray) -> np.ndarray:
        """p (3, ...)：每个点到点云大约多远，只用来粗筛。"""
        return self.field(p) if self.tree is not None else np.full(p.shape[1:], FAR_M)

    def near(self, p: np.ndarray, far_m: float = FAR_M, hit_m: float = 0.0, block: int = 256) -> np.ndarray:
        """和 gap 一样，一次给很多组时分块算。"""
        return np.concatenate([self.gap(p[:, i : i + block], far_m, hit_m) for i in range(0, p.shape[1], block)]) if p.shape[1] else np.zeros(0)

    def gap(self, p: np.ndarray, far_m: float = FAR_M, hit_m: float = 0.0) -> np.ndarray:
        """p (3, N, M)：每组 M 个点到点云的最小距离 (N,)。

        只在 hit_m 到 far_m 之间算得准，两头只求知道结论，快得多：比 far_m 远的都算 far_m；比 hit_m 近的，只保证返回的也比 hit_m 小。
        """
        out = np.full(p.shape[1], far_m)
        if self.tree is None or not p.shape[2]:
            return out
        rough = self.field(p)
        best = rough.argmin(1)
        ask = np.flatnonzero(rough[np.arange(len(best)), best] < far_m + self.miss)
        out[ask] = np.minimum(self.tree.query(p[:, ask, best[ask]].T, distance_upper_bound=far_m)[0], far_m)
        ask = ask[out[ask] >= hit_m]
        i, j = np.nonzero(rough[ask] < out[ask, None] + self.miss)          # 可能比这一点还近的
        if len(i):
            first, d = np.flatnonzero(np.diff(i, prepend=-1)), self.tree.query(p[:, ask[i], j].T, distance_upper_bound=far_m)[0]
            k = ask[i[first]]                                              # i 是排好序的，first 是每组的开头
            out[k] = np.minimum(out[k], np.minimum.reduceat(d, first))
        return out


class CollisionChecker:
    """左臂整机（连杆 + 夹爪 + 腕部相机支架）对固定障碍与实时 RGB-D 点云的安全间隙检查。"""

    def __init__(self, cfg: BenchConfig, kin: PiperKinematics) -> None:
        self.cfg = cfg
        self.kin = kin
        fine = {"link1": 0.020, "link2": 0.015, "link3": 0.014, "link4": 0.011, "link5": 0.009, "link6": 0.009}
        self.links = {name: _surface(name, sp) for name, sp in fine.items()}

        up, side, ahead, tilt = cfg.bench["wrist_camera_mount"]
        t = np.radians(float(tilt))
        forward = np.array([np.sin(t), 0.0, np.cos(t)])
        down = np.array([np.cos(t), 0.0, -np.sin(t)])
        turn = np.column_stack([np.cross(down, forward), down, forward])
        self.camera_body = _box_points(*CAMERA_BOX, n=3) @ turn.T + np.array([-up, side, ahead])
        cad_cam = np.load(WRIST_CAM_PTS_PATH).astype(np.float64)[::4]
        self.camera_all = np.concatenate([cad_cam, self.camera_body, _box_points(*MOUNT_BOX, n=3)], axis=0)
        self._palm = np.concatenate([_gripper_pts(), self.camera_all])

        # 固定工作台障碍盒（left_base 坐标系）：中立柱 + 咖啡机包络盒
        post = cfg.bench["post_box_left"]
        machine = cfg.bench["machine_box_left"]
        self.fixed_boxes = [
            ("post", np.asarray(post[0], dtype=np.float64), np.asarray(post[1], dtype=np.float64)),
            ("machine", np.asarray(machine[0], dtype=np.float64), np.asarray(machine[1], dtype=np.float64)),
        ]
        # 两台俯视相机（机身宽的方向沿 y）和它们到立柱的支架
        post_lo = self.fixed_boxes[0][1]
        for name in ("cam_high", "cam_low"):
            c = cfg.T_left_from_cam(name)[:3, 3]
            self.fixed_boxes.append((name, c - TOP_CAMERA_LO_M, c + TOP_CAMERA_HI_M))
            lo, hi = np.array([post_lo[0], post_lo[1], c[2] - 0.03]), np.array([c[0], c[1] + 0.02, c[2] + 0.03])
            self.fixed_boxes.append((f"{name}_mount", lo, hi))
        self.base_trees = {name: cKDTree(self.links[name]) for name in ("link1", "link2", "link3", "link4")}
        self.other_arm_y = float(cfg.safety.get("other_arm_y_limit_m", cfg.bench["other_arm_y_left"]))
        self.table_below_board = float(cfg.safety["table_below_board_m"])

    def _above(self, p: np.ndarray) -> np.ndarray:
        """p (3, ...) 离木板上表面的高度，同 cfg.height_above_board。"""
        a, b, c, d = self.cfg.T_board_left[2]
        return a * p[0] + b * p[1] + c * p[2] + d

    def quick_batch(self, q: np.ndarray, opening_m: float, cloud: Cloud, *, carried: np.ndarray | None = None, stop_below: float = 0.0) -> np.ndarray:
        """一次粗查很多个关节构型 (N, 6)：连杆、夹爪和夹着的物体离固定障碍、点云够不够远。

        返回每个构型的余量（最近距离减去要求的距离，米），小于 stop_below 的不再往下算。用的是稀疏的点和格子，过了的还要细查。
        """
        poses, spare = self.kin.fk_batch(q), np.full(len(q), FAR_M)
        fl, fr = _finger_pts(int(round(np.clip(opening_m, 0.0, 0.10) * 1000)))
        thin = lambda p, n: p[:: max(1, len(p) // n)]        # noqa: E731
        min_obs, min_fix = float(self.cfg.safety["min_obstacle_clearance_m"]), float(self.cfg.safety["min_fixture_clearance_m"])
        parts = [("link6", carried, CARRIED_GAP_M, 0.012)] if carried is not None else []
        parts += [("link6", thin(np.vstack([fl, fr]), 240), min(min_obs, FINGER_OBSTACLE_GAP_M), min_fix)]
        parts += [("link6", thin(_gripper_pts(), 300), min_obs, min_fix), ("link6", thin(self.camera_all, 160), min_obs, min_fix)]
        parts += [(name, thin(self.links[name], 100), min_obs, min_fix) for name in ("link5", "link4", "link3")]
        for name, local, gap_obs, gap_box in parts:
            idx = np.flatnonzero(spare >= stop_below)
            if not len(idx):
                break
            p = _placed(poses[name][idx], local)
            span = p.min(2), p.max(2)
            room = np.minimum(cloud.rough(p).min(1) - gap_obs, span[0][1] - self.other_arm_y)
            room = np.minimum(room, self._above(p).min(1) + self.table_below_board - 0.004)
            for _, lo, hi in self.fixed_boxes:
                room = np.minimum(room, _box_gaps(p, span, lo, hi, room + gap_box) - gap_box)
            spare[idx] = np.minimum(spare[idx], room)
        return spare

    def arm_batch(self, q: np.ndarray, opening_m: float, carried: np.ndarray | None = None) -> np.ndarray:
        """很多个关节构型 (N, 6) 下整条手臂（可以带上夹着的物体）表面的点 (N, M, 3)，left_base。"""
        poses = self.kin.fk_batch(q)
        hand = [_gripper_pts(), *_finger_pts(int(round(np.clip(opening_m, 0.0, 0.10) * 1000))), self.camera_all, *([carried] if carried is not None else [])]
        parts = [*self.links.items(), ("link6", np.vstack(hand))]
        return np.concatenate([np.matmul(p, poses[n][:, :3, :3].transpose(0, 2, 1)) + poses[n][:, None, :3, 3] for n, p in parts], axis=1)

    def arm_points(self, q: np.ndarray, opening_m: float = 0.095) -> dict[str, np.ndarray]:
        poses = self.kin.link_poses(q)
        out: dict[str, np.ndarray] = {}
        for name, local in self.links.items():
            T = poses[name]
            out[name] = local @ T[:3, :3].T + T[:3, 3]
        T6 = poses["link6"]
        R6, t6 = T6[:3, :3], T6[:3, 3]
        fl, fr = _finger_pts(int(round(np.clip(opening_m, 0.0, 0.10) * 1000)))
        out["gripper"] = _gripper_pts() @ R6.T + t6
        out["finger_l"] = fl @ R6.T + t6
        out["finger_r"] = fr @ R6.T + t6
        out["camera"] = self.camera_all @ R6.T + t6
        out["camera_body"] = self.camera_body @ R6.T + t6
        return out

    def all_arm_cloud(self, q: np.ndarray, opening_m: float = 0.095) -> np.ndarray:
        pts = self.arm_points(q, opening_m)
        return np.concatenate([pts[k] for k in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper", "finger_l", "finger_r", "camera")], axis=0)

    def _base_gap(self, poses: dict[str, np.ndarray], p: np.ndarray) -> np.ndarray:
        """p (3, N, M) 离左臂自己的底座、大臂、小臂多远 (N,)，最多算到 CLOSE_M。"""
        p, out = p.transpose(1, 2, 0), np.full(p.shape[1], CLOSE_M)
        for name, tree in self.base_trees.items():
            T = poses[name]
            local = np.matmul(p - T[:, None, :3, 3], T[:, :3, :3])
            out = np.minimum(out, tree.query(local, distance_upper_bound=CLOSE_M)[0].min(1))
        return out

    def gaps(self, q: np.ndarray, opening_m: float | np.ndarray, *, cloud: Cloud | None = None, carried: np.ndarray | None = None,
             carried_cloud: Cloud | None = None, target: Cloud | None = None) -> dict[str, np.ndarray]:
        """一次算很多个关节构型 (N, 6) 的各种间隙，每项 (N,)。opening_m 可以每个构型不同。

        carried: 夹着的物体在 link6 坐标系里的点 (M, 3)，不给 carried_cloud 时也和 cloud 比。target: 要抓的物体，还没抓的时候也不能碰。
        """
        poses = self.kin.fk_batch(q)
        width = np.round(np.clip(np.broadcast_to(opening_m, len(q)), 0.0, 0.10) * 1000).astype(int)
        own = {w: np.vstack(_finger_pts(int(w))) for w in np.unique(width)}
        body = np.concatenate([*(_placed(poses[n], self.links[n]) for n in ("link3", "link4", "link5", "link6")), _placed(poses["link6"], self._palm)], axis=2)
        fingers, upper = np.empty((3, len(q), len(next(iter(own.values()))))), _placed(poses["link2"], self.links["link2"])
        for w, local in own.items():
            fingers[:, width == w] = _placed(poses["link6"][width == w], local)
        (x0, x1), (y0, y1) = self.cfg.board["x_range_m"], self.cfg.board["y_range_m"]

        def over(p: np.ndarray) -> np.ndarray:
            return (p[0] > x0 - BOARD_EDGE_M) & (p[0] < x1 + BOARD_EDGE_M) & (p[1] > y0 - BOARD_EDGE_M) & (p[1] < y1 + BOARD_EDGE_M)

        high_b, high_f = self._above(body), self._above(fingers)
        limits = self.kin.rig.joint_limits
        out = {
            "hard_margin": np.minimum(q - limits[:, 0], limits[:, 1] - q).min(1),
            "joint_margin": np.minimum(q - self.kin.lower, self.kin.upper - q).min(1),
            "table_gap": np.minimum(high_b.min(1), high_f.min(1)) + self.table_below_board,
            "finger_board_gap": np.minimum(np.where(over(fingers), high_f, 1.0).min(1), 1.0),
            "body_board_gap": np.minimum(np.where(over(body), high_b, 1.0).min(1), 1.0),
            "other_arm_gap": np.minimum(np.minimum(body[1].min(1), fingers[1].min(1)), upper[1].min(1)) - self.other_arm_y,
            "cam_self_gap": self._base_gap(poses, _placed(poses["link6"], self.camera_body)),
        }
        parts = [(p, (p.min(2), p.max(2))) for p in (body, fingers, upper)]
        for name, lo, hi in self.fixed_boxes:
            out[f"{name}_gap"] = np.min([_box_gaps(p, span, lo, hi, CLOSE_M) for p, span in parts], axis=0)
        if cloud is not None:
            out["finger_obs_gap"], out["body_obs_gap"] = cloud.gap(fingers, CLOSE_M), cloud.gap(body, CLOSE_M)
            out["obs_gap"] = np.minimum(out["finger_obs_gap"], out["body_obs_gap"])
        if target is not None:
            out["target_gap"] = np.minimum(target.gap(fingers, CLOSE_M), target.gap(body, CLOSE_M))
        if carried is not None:
            c = _placed(poses["link6"], carried)
            low, span = self._above(c), (c.min(2), c.max(2))
            out["carry_floor_gap"] = np.where(over(c), low, low + self.table_below_board).min(1)
            out["carry_box_gap"] = np.min([_box_gaps(c, span, lo, hi, CLOSE_M) for _, lo, hi in self.fixed_boxes], axis=0)
            out["carry_self_gap"] = self._base_gap(poses, c)
            around = carried_cloud or cloud
            out["carry_obs_gap"] = around.gap(c, CLOSE_M) if around is not None else np.full(len(q), CLOSE_M)
        return out

    def check_states(self, q: np.ndarray, opening_m: float | np.ndarray, *, cloud: Cloud | None = None, min_obs_gap: float | None = None,
                     carried: np.ndarray | None = None, carried_cloud: Cloud | None = None, target: Cloud | None = None, target_gap: float = 0.0,
                     tight: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """一次检查很多个关节构型 (N, 6)，返回 (行不行 (N,), 离点云最近多少 (N,), 不行的原因)。

        tight: 正在伸进挤在一起的东西中间（或者从那里退出来），允许离得很近。
        """
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        g = self.gaps(q, opening_m, cloud=cloud, carried=carried, carried_cloud=carried_cloud, target=target)
        min_obs = float(self.cfg.safety["min_obstacle_clearance_m"] if min_obs_gap is None else min_obs_gap)
        min_fix, min_tbl = float(self.cfg.safety["min_fixture_clearance_m"]), float(self.cfg.safety["min_table_clearance_m"])
        rules = [("hard_margin", 0.012, "joint_limit"), ("table_gap", min_tbl, "table_collision"), ("finger_board_gap", FINGER_BOARD_GAP_M, "finger_board"),
                 ("body_board_gap", BODY_BOARD_GAP_M, "body_board"), ("other_arm_gap", 0.0, "other_arm_boundary"), ("cam_self_gap", 0.012, "wrist_cam_self")]
        rules += [(f"{name}_gap", min_fix, f"{name}_collision") for name, _, _ in self.fixed_boxes]
        if cloud is not None:
            finger, body = (TIGHT_FINGER_M, TIGHT_BODY_M) if tight else (min(min_obs, FINGER_OBSTACLE_GAP_M), min_obs)
            rules += [("finger_obs_gap", finger, "finger_obs_collision"), ("body_obs_gap", body, "obs_collision")]
        if target is not None:
            rules.append(("target_gap", target_gap, "target_collision"))
        if carried is not None:
            rules += [("carry_floor_gap", 0.004, "carry_floor_gap"), ("carry_box_gap", 0.012, "carry_box_gap"), ("carry_self_gap", 0.015, "carry_self_gap"), ("carry_obs_gap", CARRIED_GAP_M, "carry_obs_gap")]
        ok, why = np.isfinite(q).all(1), [""] * len(q)
        for key, need, text in rules:
            for i in np.flatnonzero(ok & ~(g[key] >= need)):
                ok[i], why[i] = False, f"{text}({g[key][i] * 1000:.1f}mm)"
        near = [g[k] for k in ("obs_gap", "target_gap") if k in g]
        return ok, np.min(near, axis=0) if near else np.full(len(q), 999.0), why

    def check_state(self, q: np.ndarray, opening_m: float, **what: Any) -> tuple[bool, float, str]:
        """检查一个关节构型，返回 (行不行, 离点云最近多少, 不行的原因)。what 同 check_states。"""
        ok, gap, why = self.check_states(q, opening_m, **what)
        return bool(ok[0]), float(gap[0]), why[0] or "ok"

    def check_path(self, path: np.ndarray, opening_m: float, **what: Any) -> tuple[int, float, str]:
        """沿路径逐点检查，返回 (能走到第几个点, 走过的点离点云最近多少, 停下的原因；全程能走时为空)。what 同 check_states。"""
        worst = 999.0
        for i in range(0, len(path), 24):
            ok, gap, why = self.check_states(path[i : i + 24], opening_m, **what)
            bad = np.flatnonzero(~ok)
            n = int(bad[0]) if len(bad) else len(ok)
            worst = min(worst, float(gap[:n].min())) if n else worst
            if len(bad):
                return i + n, worst, why[n]
        return len(path), worst, ""

    def check_segment(self, q_start: np.ndarray, q_end: np.ndarray, opening_m: float, *, step_rad: float = 0.035, **what: Any) -> tuple[bool, str, float]:
        """稠密插值检查一段关节轨迹，返回 (行不行, 原因, 离点云最近多少)。what 同 check_states。"""
        n = max(2, int(np.ceil(float(np.max(np.abs(q_end - q_start))) / step_rad)) + 1)
        a = np.linspace(0.0, 1.0, n)[:, None]
        k, gap, why = self.check_path((1.0 - a) * q_start + a * q_end, opening_m, **what)
        return k == n, f"alpha={a[k, 0]:.2f}:{why}" if why else "ok", gap
