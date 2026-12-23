"""用已有照片重新标定两台俯视相机（离线、只读：不碰相机和机械臂）。

三类证据一起解：
  1. 左腕相机在 26 个姿态下看到的棋盘格（12-21 标定当天）；
  2. 两台俯视相机看到的同一块棋盘格 —— 两台相机因此绑在同一块板上，手臂模型的误差会表现为两台相机共同的偏移；
  3. 两台俯视相机里夹爪的轮廓（关节角已知的照片，只用 12-23 02:39 之前、手臂状态正常时拍的）。

模型（--mode）：
  rigid  只修相机位姿
  zeros  再加关节零位误差
  sag    再加大臂受重力的下垂

用法：
  python tools/calibrate_from_photos.py --mode rigid                      # 解一次，打印结果
  python tools/calibrate_from_photos.py --mode rigid --leave c035046      # 留出一个姿态，检查没用过的姿态偏多少毫米
  python tools/calibrate_from_photos.py --mode rigid --write              # 把新标定写进 config/
  python tools/calibrate_from_photos.py --board <快照目录>... --write     # 用深度量木板平面，写进 config/task_roi.json
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from anygrasp_real import CONFIG_DIR  # noqa: E402
from anygrasp_real.cameras import CameraView, load_snapshot  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.kinematics import TIP_Z_M, PiperKinematics  # noqa: E402
from anygrasp_real.lens import Lens  # noqa: E402
from handeye import HandEye, Shot  # noqa: E402

DATA = Path(os.environ.get("CALIB_DATA", "/home/phl/workspace"))
CAMS = ("cam_high", "cam_low")
# 厂家内参 (fx, fy, cx, cy)
F480 = {0: (605.210205, 603.928223, 327.006500, 253.002716), 1: (605.324463, 604.721252, 323.536530, 254.284256)}
F1080 = {0: (1361.7230225, 1358.838501, 975.7645874, 569.2561035), 1: (1361.9799805, 1360.6228027, 967.9572144, 572.1395874)}
# 拟合得到的镜头（棋盘格角点 + 两相机匹配点 + 深度一起定的；钢尺独立核对：100 mm 量得 100.0~100.3）
LENS = {
    0: Lens(0.987, 0.1086, -0.0933, -0.3857, (1.1854, -2.8855), 1.0153),
    1: Lens(0.9933, 0.085, -0.1141, -0.2198, (-1.9556, -0.7157), 1.0153),
}
COLS, ROWS, PITCH = 11, 8, 0.015
PIVOT = np.array([0.295, 0.0, 0.015])            # 木板中心（旧坐标）
OPEN_READING = 0.0946                            # 夹爪全开时的读数
PARK = np.radians([-3.35, 1.23, -7.2, -6.52, 8.99, 3.97])

CELLS = {r * (COLS - 1) + c: (r, c) for r in range(ROWS - 1) for c in range(COLS - 1) if (r + c) % 2 == 0}
CORNERS = np.array([[(c + a) * PITCH, (r + b) * PITCH, 0.0] for _, (r, c) in sorted(CELLS.items()) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
ALL88 = np.array([(c * PITCH, r * PITCH, 0.0) for r in range(ROWS) for c in range(COLS)])

cfg = load_bench_config()
kin = PiperKinematics(cfg.left_arm)
OFFSET = cfg.left_arm.offsets


def mat(p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(p[3:6]).as_matrix(), p[:3]
    return T


def vec(T: np.ndarray) -> np.ndarray:
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()]


# ---------------------------------------------------------------- 数据
class Bench:
    """标定当天的棋盘格数据。"""

    def __init__(self) -> None:
        d = DATA / "tablet_tap/runs/wrist_calib_bench_left_run_20261221_012012"
        S, V = json.loads((d / "summary.json").read_text()), json.loads((d / "views.json").read_text())
        k = S["intrinsics"]
        self.KW, self.DW = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]), np.array(k["dist"])
        self.q = np.array([v["q"] for v in V])
        self.uv = [np.concatenate([np.array(v["markers"][str(i)]) for i in sorted(CELLS)]) for v in V]
        self.W0, self.B0 = vec(np.array(S["camera_in_flange"])), vec(np.array(S["board_in_base"]))
        old = json.loads((CONFIG_DIR / "frame_20261221.json").read_text())["cameras"]
        self.old = {c: np.array(old[n]["left_base_from_camera"]) for c, n in enumerate(CAMS)}
        self.cam_from_board = {c: self._board_pose(c) for c in (0, 1)}

    def _board_pose(self, c: int) -> np.ndarray:
        g = cv2.imread(str(DATA / f"tablet_tap/runs/bench_cameras_20261221_014558/{CAMS[c]}.png"), cv2.IMREAD_GRAYSCALE)
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        uv = cv2.findChessboardCornersSB(g, (COLS, ROWS), flags=flags)[1].reshape(-1, 2).astype(np.float64)
        best = None
        for u in (uv, uv[::-1]):                      # 角点顺序可能倒过来：选和旧标定一致的那个
            n = LENS[c].normalise(u, F1080[c])
            _, r, t = cv2.solvePnP(ALL88, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
            _, r, t = cv2.solvePnP(ALL88, n, np.eye(3), None, r, t, True)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t[:, 0]
            e = np.linalg.norm((mat(self.B0) @ np.linalg.inv(T))[:3, 3] - self.old[c][:3, 3])
            if best is None or e < best[0]:
                best = (e, T)
        return best[1]


def _view(c: int, img: np.ndarray, *, wide: bool = False) -> CameraView:
    f = F480[c]
    if not wide:
        im = LENS[c].rectify(img, f)
    else:                                             # 1080p 照片视野更宽，缩到同样的焦距
        s = f[0] / F1080[c][0]
        im = cv2.GaussianBlur(img, (0, 0), 0.5 * np.sqrt(1 / s**2 - 1))
        f = (f[0], f[1], f[2] + 106.0, f[3])
        im = LENS[c].rectify(im, F1080[c], f, (852, 480), cv2.INTER_LINEAR)
    return CameraView(CAMS[c], "", im, np.full(im.shape[:2], np.nan, np.float32), *f, np.eye(4))


def load_shots() -> tuple[list[Shot], set[str]]:
    """返回 (照片, 夹爪只露出一小部分、需要先有好初值的姿态名)。"""
    shots: list[Shot] = []

    def scene(name: str, d: Path) -> None:
        q = np.radians(json.loads((d / "left_q.json").read_text())) - OFFSET
        for c, n in enumerate(CAMS):
            shots.append(Shot(name, q, _view(c, cv2.imread(str(d / f"{n}.png"))), c, OPEN_READING))

    for r in ("20261222_035046", "20261222_224123", "20261222_045313", "20261222_050531"):
        scene("c" + r[-6:], DATA / f"piper-coffee/runs/{r}/scene")
    scene("t222434", DATA / "tablet_tap/runs/coffee/20261221_222434/scene")
    for c, n in enumerate(CAMS):
        img = cv2.imread(str(DATA / f"tablet_tap/runs/bench_cameras_20261221_014558/{n}.png"))
        shots.append(Shot("day0145", PARK, _view(c, img, wide=True), c, OPEN_READING))
    teach = DATA / "tablet_tap/runs/coffee/teach/20261221_210549"
    rows = [[float(x) if x else np.nan for x in r] for r in list(csv.reader(open(teach / "left.csv")))[1:]]
    A = np.array(rows)
    for c, f in ((0, "1797905152.84"), (1, "1797905674.23"), (1, "1797905850.86")):
        t = float(f)
        w = (A[:, 0] > t - 0.35) & (A[:, 0] < t + 0.05)
        q = np.radians(np.median(A[w][:, 4:10], axis=0)) - OFFSET
        img = cv2.imread(str(teach / CAMS[c] / f"{f}.jpg"))
        shots.append(Shot("r" + f[6:10], q, _view(c, img), c, float(np.median(A[w][:, 10])) / 1000))
    return shots, {"c045313", "c050531"}


# ---------------------------------------------------------------- 联合求解
class Fit:
    """未知数：腕部相机 6、棋盘在基座里 6、关节零位 6、下垂 2、夹爪开度的共同偏差 1、每个姿态的关节小误差 6×P。"""

    def __init__(self, bench: Bench, shots: list[Shot], mode: str) -> None:
        self.bench, self.shots, self.he = bench, shots, HandEye(kin, shots)
        self.poses = [("board", i) for i in range(len(bench.q))] + [("shot", n) for n in sorted({s.name for s in shots})]
        self.n = 21 + 6 * len(self.poses)
        self.free = np.ones(self.n, bool)
        self.free[12:18] = mode != "rigid"
        self.free[12] = False                         # 第 1 关节零位和相机绕 z 转分不开
        self.free[18:20] = mode == "sag"
        self.sigma = np.r_[[np.inf] * 12, np.radians([1.5] * 6), np.radians([0.7] * 2), 0.004, np.radians(np.full(6 * len(self.poses), 0.15))]
        self.x0 = np.r_[bench.W0, bench.B0, np.zeros(self.n - 12)]

    def q(self, x: np.ndarray, q: np.ndarray, pose, noise: bool = True) -> np.ndarray:
        T = kin.fk_link6(q)
        reach = np.hypot(T[0, 3], T[1, 3]) / 0.4
        d = x[12:18].copy()
        d[1] += x[18] * reach
        d[2] += x[19] * reach
        if noise and pose is not None:
            i = 21 + 6 * self.poses.index(pose)
            d = d + x[i : i + 6]
        return q + d

    def cam_from_base(self, x: np.ndarray, c: int) -> np.ndarray:
        return self.bench.cam_from_board[c] @ np.linalg.inv(mat(x[6:12]))

    def project(self, x, s: Shot, loc, mv, noise=True) -> np.ndarray:
        T = self.cam_from_base(x, s.cam) @ kin.fk_link6(self.q(x, s.q, ("shot", s.name), noise))
        p = (loc + mv * (s.opening + x[20])) @ T[:3, :3].T + T[:3, 3]
        v = s.view
        return np.column_stack([v.fx * p[:, 0] / p[:, 2] + v.cx, v.fy * p[:, 1] / p[:, 2] + v.cy])

    def outline(self, x, s: Shot, reach: int, noise=True):
        self.he.pixels = lambda _x, _s, loc, mv: self.project(x, _s, loc, np.broadcast_to(mv, loc.shape), noise)
        return self.he.matches(None, s, reach)

    def board_uv(self, x, i: int) -> np.ndarray:
        T = np.linalg.inv(kin.fk_link6(self.q(x, self.bench.q[i], ("board", i))) @ mat(x[:6])) @ mat(x[6:12])
        p = CORNERS[::4] @ T[:3, :3].T + T[:3, 3]
        return cv2.projectPoints(p, np.zeros(3), np.zeros(3), self.bench.KW, self.bench.DW)[0].reshape(-1, 2)

    def _columns(self, pose, *, wrist: bool) -> np.ndarray:
        i = 21 + 6 * self.poses.index(pose)
        c = np.r_[np.arange(0 if wrist else 6, 21 if not wrist else 20), np.arange(i, i + 6)]
        return c[self.free[c]]

    def run(self, x: np.ndarray, use: list[str], reaches: list[int]) -> np.ndarray:
        x = x.copy()
        step = np.full(self.n, 1e-5)
        for reach in reaches:
            edges = []
            for s in self.shots:
                r = self.outline(x, s, reach) if s.name in use else None
                if r is not None and len(r[3]) >= 20:
                    loc, mv, n, dist, _ = r
                    edges.append((s, loc, mv, n, (self.project(x, s, loc, mv) * n).sum(1) + dist, np.sqrt(40 / max(40, len(dist)))))
            for _ in range(3):
                w2 = 1.0 / self.sigma**2
                A, b = np.diag(w2), -x * np.where(np.isfinite(self.sigma), w2, 0.0)
                for i in range(len(self.bench.q)):
                    col = self._columns(("board", i), wrist=True)
                    e = (self.bench.uv[i][::4] - self.board_uv(x, i)).ravel()
                    J = np.column_stack([(self.board_uv(x + step * (np.arange(self.n) == j), i) - self.board_uv(x, i)).ravel() / step[j] for j in col])
                    A[np.ix_(col, col)] += J.T @ J
                    b[col] += J.T @ e
                for s, loc, mv, n, target, w in edges:
                    col = self._columns(("shot", s.name), wrist=False)
                    p0 = self.project(x, s, loc, mv)
                    e = target - (p0 * n).sum(1)
                    J = np.column_stack([((self.project(x + step * (np.arange(self.n) == j), s, loc, mv) - p0) * n).sum(1) / step[j] for j in col])
                    ww = w**2 / np.sqrt(1.0 + (e / 1.5) ** 2)
                    A[np.ix_(col, col)] += (J * ww[:, None]).T @ J
                    b[col] += J.T @ (ww * e)
                f = np.flatnonzero(self.free)
                x[f] += np.linalg.solve(A[np.ix_(f, f)], b[f])
        return x

    def miss(self, x, names=None, reach: int = 8, noise: bool = False) -> dict[str, list]:
        out = {}
        for s in self.shots:
            if names is None or s.name in names:
                r = self.outline(x, s, reach, noise)
                if r is not None and len(r[3]) >= 20:
                    out[f"{s.name}/{CAMS[s.cam][4:]}"] = [len(r[3]), round(float(np.median(r[3])), 1), round(float(np.median(np.abs(r[3]))), 1)]
        return out

    def seen_offset(self, x, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按标定 x，照片里的夹爪比模型说的偏了多少（基座坐标，米/弧度），返回 (偏移 6, 指尖位置, 标准差)。"""
        S = [s for s in self.shots if s.name == name]
        T0 = kin.fk_link6(self.q(x, S[0].q, None))
        tip = T0[:3, 3] + TIP_Z_M * T0[:3, 2]
        y = np.zeros(6)

        def pix(y, s, loc, mv):
            w = (loc + np.asarray(mv) * (s.opening + x[20])) @ T0[:3, :3].T + T0[:3, 3]
            w = (w - tip) @ Rotation.from_rotvec(y[3:6]).as_matrix().T + tip + y[:3]
            C = self.cam_from_base(x, s.cam)
            p = w @ C[:3, :3].T + C[:3, 3]
            return np.column_stack([s.view.fx * p[:, 0] / p[:, 2] + s.view.cx, s.view.fy * p[:, 1] / p[:, 2] + s.view.cy])

        for it in range(12):
            A = np.diag(np.r_[[1 / 0.03**2] * 3, [1 / np.radians(0.7) ** 2] * 3])
            b = -A @ y
            for s in S:
                self.he.pixels = lambda _x, _s, loc, mv: pix(y, s, loc, mv)
                r = self.he.matches(None, s, max(5, int(14 * 0.85**it)))
                if r is None or len(r[3]) < 20:
                    continue
                loc, mv, n, d, _ = r
                p0 = pix(y, s, loc, mv)
                J = np.column_stack([((pix(y + 1e-4 * (np.arange(6) == j), s, loc, mv) - p0) * n).sum(1) / 1e-4 for j in range(6)])
                w = 1 / (1 + (d / 1.2) ** 2) * 50 / max(50, len(d))
                A += (J * w[:, None]).T @ J
                b += J.T @ (w * d)
            y = y + np.linalg.solve(A, b)
        return y, tip, np.sqrt(np.diag(np.linalg.inv(A)))

    def correction(self, x) -> np.ndarray:
        """旧 left_base → 新 left_base（真正的基座坐标）的刚体变换。两台相机共用。"""
        return mat(x[6:12]) @ np.linalg.inv(mat(self.bench.B0))


def describe(F: Fit, x: np.ndarray, mode: str) -> None:
    D = F.correction(x)
    noise = np.degrees(np.sqrt((x[21:].reshape(-1, 6) ** 2).mean(0)))
    e = np.concatenate([(F.board_uv(x, i) - F.bench.uv[i][::4]) for i in range(len(F.bench.q))])
    print(f"[{mode}] 木板中心在基座坐标里移动 {np.round((D[:3, :3] @ PIVOT + D[:3, 3] - PIVOT) * 1000, 1).tolist()} mm，转 {np.degrees(Rotation.from_matrix(D[:3, :3]).as_rotvec()).round(2).tolist()}°；"
          f"关节零位 {np.degrees(x[12:18]).round(2).tolist()}°，下垂 {np.degrees(x[18:20]).round(2).tolist()}°，夹爪开度偏差 {x[20] * 1000:+.1f} mm，每姿态关节误差 {noise.round(2).tolist()}°，棋盘格 {np.sqrt((e**2).sum(1).mean()):.2f} px")
    m = F.miss(x)
    print(f"   轮廓偏差（点数, 中位, 绝对中位）平均 {np.mean([v[2] for v in m.values()]):.2f} px  {m}")


# ---------------------------------------------------------------- 写配置
def _bounds(D: np.ndarray, lo_hi) -> list:
    """旧坐标系里的盒子换到新坐标系后，取能包住它的正盒子。"""
    c = np.array([[lo_hi[i][0], lo_hi[j][1], lo_hi[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ D[:3, :3].T + D[:3, 3]
    return np.round([c.min(0), c.max(0)], 4).tolist()


def write_config(F: Fit, x: np.ndarray) -> None:
    """新的相机位姿、镜头，以及所有在旧坐标系里量的固定物，一起换到新坐标系。"""
    D = F.correction(x)
    old = json.loads((CONFIG_DIR / "frame_20261221.json").read_text())
    move = lambda p: (D[:3, :3] @ np.asarray(p, float) + D[:3, 3])  # noqa: E731
    cams = {"about": "2026-12-23 用已有照片重新标定（tools/calibrate_from_photos.py），修正了镜头畸变、深度比例和约 18 mm 的高度误差。"}
    for c, n in enumerate(CAMS):
        T = mat(x[6:12]) @ np.linalg.inv(F.bench.cam_from_board[c])
        cams[n] = {"serial": old["cameras"][n]["serial"], "left_base_from_camera": T.tolist(), "lens": LENS[c].to_json()}
    cams["left_base_from_right_base"] = (D @ np.array(old["cameras"]["left_base_from_right_base"])).tolist()
    (CONFIG_DIR / "cameras.json").write_text(json.dumps(cams, indent=1, ensure_ascii=False) + "\n")

    rig = json.loads((CONFIG_DIR / "rig.json").read_text())
    for k in ("post_box_left", "machine_box_left"):
        rig["bench"][k] = _bounds(D, old[k])
    (CONFIG_DIR / "rig.json").write_text(json.dumps(rig, indent=1, ensure_ascii=False) + "\n")

    task = json.loads((CONFIG_DIR / "task_roi.json").read_text())
    b, bo = task["board"], old["board"]
    mid = np.array([np.mean(bo["x_range_m"]), np.mean(bo["y_range_m"]), bo["surface_z_m"]])
    centre, n = move(mid), D[:3, 2]
    b["centre_xy_m"] = np.round(centre[:2], 4).tolist()
    b["surface_z_m"], b["slope_xy"] = round(float(centre[2]), 4), np.round([-n[0] / n[2], -n[1] / n[2]], 5).tolist()
    b["x_range_m"], b["y_range_m"] = (np.round(np.array(bo[k]) + centre[i] - mid[i], 4).tolist() for i, k in enumerate(("x_range_m", "y_range_m")))
    task["safety"]["table_below_board_m"] = round(bo["surface_z_m"] - old["table_z_m"], 4)
    k, ko = task["basket"], old["basket"]
    at = np.array([*ko["center_xy_m"], ko["rim_z_fallback_m"]])
    d = move(at) - at
    k["center_xy_m"] = np.round(np.array(ko["center_xy_m"]) + d[:2], 4).tolist()
    for i, r in enumerate(("roi_x_range_m", "roi_y_range_m")):
        k[r] = np.round(np.array(ko[r]) + d[i], 4).tolist()
    for r in ("rim_z_fallback_m", "handle_z_fallback_m", "max_drop_z_m", "min_drop_z_m"):
        k[r] = round(ko[r] + d[2], 4)
    k["drop_candidates_xy_m"] = np.round(np.array(ko["drop_candidates_xy_m"]) + d[:2], 4).tolist()
    (CONFIG_DIR / "task_roi.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    print(f"已写入 config/：木板中心 z={b['surface_z_m'] * 1000:.1f} mm，竹篮移动 {np.round(d * 1000, 1).tolist()} mm；接着跑 --board 用深度实测板面")


def measure_board(snapshots: list[Path], write: bool) -> None:
    """用两台相机的深度量木板上表面在 left_base 里的平面（逐张拟合，取中位数）。"""
    fresh = load_bench_config()
    cx, cy = fresh.board["centre_xy_m"]
    (x0, x1), (y0, y1) = fresh.board["x_range_m"], fresh.board["y_range_m"]
    rows = {n: [] for n in CAMS}
    for d in snapshots:
        for n, v in load_snapshot(fresh, d).items():
            p, _ = v.unproject()
            p = p[(p[:, 0] > x0 + 0.02) & (p[:, 0] < x1 - 0.02) & (p[:, 1] > y0 + 0.015) & (p[:, 1] < y1 - 0.02)]
            h = fresh.height_above_board(p)
            p, h = p[np.abs(h) < 0.03], h[np.abs(h) < 0.03]
            if len(p) < 6000:
                continue
            cnt, e = np.histogram(h, np.arange(-0.03, 0.031, 0.001))
            cnt = np.convolve(cnt, np.ones(5), "same")
            low = np.flatnonzero(cnt > 0.5 * cnt.max())[0]                  # 板面是最低的那个大平面，物体平顶在它上面
            pk = e[low + int(np.argmax(cnt[low : low + 6]))]
            q = p[np.abs(h - pk) < 0.008]
            for _ in range(8):
                A = np.column_stack([q[:, 0] - cx, q[:, 1] - cy, np.ones(len(q))])
                k = np.linalg.lstsq(A, q[:, 2], rcond=None)[0]
                r = q[:, 2] - A @ k
                q = q[np.abs(r) < max(2.5 * np.median(np.abs(r)), 0.0015)]
            if len(q) > 5000:
                rows[n].append([k[2], k[0], k[1], len(q)])
    out = []
    for n in CAMS:
        R = np.array(rows[n])
        m, sd = np.median(R, 0), np.percentile(np.abs(R - np.median(R, 0)), 80, axis=0)
        out.append(m[:3])
        print(f"  {n}: {len(R)} 张，木板中心 z={m[0] * 1000:.1f}±{sd[0] * 1000:.1f} mm，沿 x 倾斜 {np.degrees(np.arctan(m[1])):+.2f}±{np.degrees(sd[1]):.2f}°，沿 y {np.degrees(np.arctan(m[2])):+.2f}±{np.degrees(sd[2]):.2f}°")
    z, a, b = np.mean(out, axis=0)
    print(f"  两台平均：z={z * 1000:.1f} mm，倾斜 x {np.degrees(np.arctan(a)):+.2f}° y {np.degrees(np.arctan(b)):+.2f}°")
    if write:
        task = json.loads((CONFIG_DIR / "task_roi.json").read_text())
        task["board"]["surface_z_m"], task["board"]["slope_xy"] = round(float(z), 4), [round(float(a), 5), round(float(b), 5)]
        (CONFIG_DIR / "task_roi.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("rigid", "zeros", "sag"), default="rigid")
    ap.add_argument("--leave", default="", help="留出的姿态名，逗号分隔")
    ap.add_argument("--write", action="store_true", help="写进 config/")
    ap.add_argument("--board", nargs="*", default=None, help="只量木板平面：给出快照目录")
    ap.add_argument("--save", default="", help="把解存成 .npy")
    args = ap.parse_args()
    if args.board is not None:
        measure_board([Path(p) for p in args.board], args.write)
        return
    bench = Bench()
    shots, hard = load_shots()
    leave = [n for n in args.leave.split(",") if n]
    F = Fit(bench, shots, args.mode)
    names = [n for k, n in F.poses if k == "shot" and n not in leave]
    x = F.run(F.x0, [n for n in names if n not in hard], [16, 12, 10, 8, 6, 5])
    x = F.run(x, names, [8, 6, 5])                    # 露出少的姿态最后加，免得锁到线缆或相机支架的边缘
    if args.save:
        np.save(args.save, x)
    if not leave:
        describe(F, x, args.mode)
        if args.write:
            write_config(F, x)
            return
    for n in leave or names:
        y, tip, sd = F.seen_offset(x, n)
        print(json.dumps({"mode": args.mode, "held_out": bool(leave), "pose": n, "tip_mm": np.round(tip * 1000).astype(int).tolist(),
                          "off_mm": np.round(y[:3] * 1000, 1).tolist(), "sd_mm": np.round(sd[:3] * 1000, 1).tolist(),
                          "turn_deg": np.degrees(y[3:]).round(1).tolist(), "px": F.miss(x, [n])}))


if __name__ == "__main__":
    main()
