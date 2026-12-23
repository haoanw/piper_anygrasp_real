"""离线仿真基准：真实空木板背景 + 按标定渲染的物体（带 D435 式边缘模糊与噪声）+ MuJoCo 用真实夹爪网格判定抓取。

只用于离线评测，不碰相机和机械臂。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
import trimesh

from anygrasp_real import MODELS_DIR
from anygrasp_real.cameras import CameraView, load_snapshot
from anygrasp_real.collision import FINGER_ORIGIN_Z
from anygrasp_real.segment import fit_board_plane, in_board

OBJ_DIR = Path("/home/phl/workspace/RoboTwin/assets/objects")
CACHE = Path(__file__).resolve().parents[1] / "runs" / "sim_cache"
GRIP_N = 6.0
MU_FINGER, MU_BOARD = 0.5, 0.4


# ---------------------------------------------------------------- 背景
def build_background(cfg, live_runs: Path) -> dict:
    """用多张真实快照拼出没有物体的木板（每个像素取没被物体占据的那些快照）。"""
    out = CACHE / "background.npz"
    if out.exists():
        z = np.load(out)
        return {k: z[k] for k in z.files}
    CACHE.mkdir(parents=True, exist_ok=True)
    stacks: dict[str, list] = {"cam_high": [], "cam_low": []}
    for d in sorted(live_runs.glob("web_*/snapshot")):
        if d.parent.name[-6:] in ("024000", "024004"):   # 手臂伸在画面里
            continue
        views = load_snapshot(cfg, d)
        hv = views["cam_high"]
        p, _ = hv.unproject(z_min=0.14, z_max=1.5)
        if len(p) < 200000 or fit_board_plane(p, cfg) is None:
            continue
        for n in stacks:
            v = views[n]
            pts, uv = v.unproject(z_min=0.14, z_max=1.5)
            fit = fit_board_plane(pts, cfg)
            if fit is None:
                continue
            h = np.zeros(v.depth_m.shape, np.float32)
            sel = in_board(pts, cfg, 0.05)
            h[uv[sel, 1], uv[sel, 0]] = fit.height(pts[sel])
            busy = cv2.dilate((np.abs(h) > 0.006).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
            stacks[n].append((np.where(busy, np.nan, v.depth_m), np.where(busy[..., None], np.nan, v.rgb_bgr.astype(np.float32)), v.depth_m, v.rgb_bgr))
    res = {}
    for n, st in stacks.items():
        with np.errstate(all="ignore"):
            import warnings

            warnings.simplefilter("ignore")
            depth, rgb = np.nanmedian([s[0] for s in st], axis=0), np.nanmedian([s[1] for s in st], axis=0)
            depth = np.where(np.isfinite(depth), depth, np.nanmedian([s[2] for s in st], axis=0))
            rgb = np.where(np.isfinite(rgb), rgb, np.median([s[3] for s in st], axis=0))
        res[f"{n}_depth"], res[f"{n}_bgr"] = depth.astype(np.float32), np.clip(rgb, 0, 255).astype(np.uint8)
    np.savez_compressed(out, **res)
    return res


# ---------------------------------------------------------------- 物体
def load_parts(name: str, variant: int | None = None) -> list[trimesh.Trimesh] | None:
    """读出物体的凸分解碰撞网格（米，z 朝上）。"""
    d = OBJ_DIR / name
    files = sorted((d / "collision").glob("base*.glb"), key=lambda p: int(p.stem[4:] or 0))
    if not files:
        return None
    f = files[0] if variant is None else files[variant % len(files)]
    meta = d / f"model_data{f.stem[4:]}.json"
    if not meta.exists():
        return None
    scale = json.loads(meta.read_text()).get("scale")
    if scale is None:
        return None
    g = trimesh.load(f)
    parts = g.dump() if hasattr(g, "dump") else [g]
    up = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    out = []
    for m in parts:
        m = m.copy()
        m.apply_scale(np.broadcast_to(np.asarray(scale, dtype=float), 3))
        m.apply_transform(up)
        if len(m.vertices) >= 4:
            out.append(m)
    c = trimesh.util.concatenate(out).bounds.mean(axis=0)
    for m in out:
        m.apply_translation(-c)
    return out


def _stl(m: trimesh.Trimesh) -> bytes:
    return m.export(file_type="stl")


def _gripper_assets() -> tuple[dict[str, bytes], dict[str, list[str]]]:
    """夹爪掌体与两指的凸块（link6 坐标系，手指在开度 0 的位置）。"""
    assets, names = {}, {"palm": [], "fl": [], "fr": []}
    stand = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    flip = np.diag([-1.0, -1.0, 1.0])
    cdir = MODELS_DIR / "piper" / "Collision"
    for key, fn, rot, z in (("palm", "gripper_base_v100", np.eye(3), 0.0), ("fl", "link8", flip @ stand, FINGER_ORIGIN_Z), ("fr", "link7", stand, FINGER_ORIGIN_Z)):
        mesh = trimesh.load(cdir / f"{fn}_acd.obj", force="mesh")
        for i, part in enumerate(mesh.split(only_watertight=False)):
            v = part.vertices @ rot.T + np.array([0, 0, z])
            hull = trimesh.convex.convex_hull(v)
            if hull.volume < 1e-9:
                continue
            n = f"{key}{i}"
            assets[f"{n}.stl"] = _stl(hull)
            names[key].append(n)
    return assets, names


_GRIP = None


def _model(parts: list[trimesh.Trimesh], mass: float, board_z: float, with_gripper: bool) -> mujoco.MjModel:
    global _GRIP
    if _GRIP is None:
        _GRIP = _gripper_assets()
    ga, gn = _GRIP
    assets = {f"o{i}.stl": _stl(m) for i, m in enumerate(parts)}
    meshes = "".join(f'<mesh name="o{i}" file="o{i}.stl"/>' for i in range(len(parts)))
    ogeoms = "".join(f'<geom type="mesh" mesh="o{i}" mass="{mass / len(parts):.6f}" friction="{MU_FINGER} 0.01 0.0005" condim="4" group="1"/>' for i in range(len(parts)))
    grip = eq = act = ""
    if with_gripper:
        assets.update(ga)
        meshes += "".join(f'<mesh name="{n}" file="{n}.stl"/>' for v in gn.values() for n in v)
        geo = lambda key: "".join(f'<geom type="mesh" mesh="{n}" mass="0.02" friction="{MU_FINGER} 0.01 0.0005" condim="4" contype="2" conaffinity="1"/>' for n in gn[key])  # noqa: E731
        grip = f'''<body name="hand" pos="0 0 1" gravcomp="1"><freejoint/>{geo("palm")}
          <body name="fl" gravcomp="1"><joint name="jl" type="slide" axis="0 1 0" range="0 0.05" limited="true" damping="6"/>{geo("fl")}</body>
          <body name="fr" gravcomp="1"><joint name="jr" type="slide" axis="0 -1 0" range="0 0.05" limited="true" damping="6"/>{geo("fr")}</body></body>'''
        eq = '<equality><joint joint1="jl" joint2="jr" solref="0.004 1"/></equality>'
        act = f'<actuator><position name="g" joint="jl" kp="900" dampratio="1" forcerange="-{2 * GRIP_N} {2 * GRIP_N}"/></actuator>'
    xml = f'''<mujoco><compiler angle="radian"/><option timestep="0.002" cone="elliptic" impratio="5" gravity="0 0 -9.81"/>
    <asset>{meshes}</asset><worldbody>
    <geom name="board" type="box" size="0.6 0.6 0.05" pos="0.3 0 {board_z - 0.05}" friction="{MU_BOARD} 0.01 0.0005" contype="1" conaffinity="3"/>
    <body name="obj" pos="0.3 0 0.3"><freejoint name="oj"/>{ogeoms}</body>{grip}</worldbody>{eq}{act}
    <size memory="60M"/></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml, assets)


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


def object_mass(parts: list[trimesh.Trimesh]) -> float:
    vol = sum(abs(m.convex_hull.volume) for m in parts)
    return float(np.clip(vol * 350.0, 0.02, 0.20))


def settle(parts: list[trimesh.Trimesh], rng: np.random.Generator, xy: np.ndarray, board_z: float, lay: bool) -> np.ndarray | None:
    """物体自然放稳后的位姿（4x4），平移到木板上的 xy。lay=True 时先放倒再松手。"""
    m = _model(parts, object_mass(parts), board_z, False)
    d = mujoco.MjData(m)
    R = trimesh.transformations.euler_matrix(np.pi / 2 if lay else 0.0, 0.0, rng.uniform(0, 2 * np.pi), "sxyz")[:3, :3]
    R = trimesh.transformations.rotation_matrix(rng.uniform(0, 2 * np.pi), [0, 0, 1])[:3, :3] @ R
    v = np.concatenate([p.vertices for p in parts]) @ R.T
    d.qpos[:3] = [0.3, 0.0, board_z - v[:, 2].min() + 0.004]
    d.qpos[3:7] = _quat(R)
    for _ in range(1500):
        mujoco.mj_step(m, d)
    if np.abs(d.qvel).max() > 0.05:
        for _ in range(1500):
            mujoco.mj_step(m, d)
    T = np.eye(4)
    T[:3, :3] = d.xmat[1 + 0].reshape(3, 3) if m.body("obj").id == 1 else d.xmat[m.body("obj").id].reshape(3, 3)
    T[:3, 3] = d.xpos[m.body("obj").id]
    if not np.isfinite(T).all() or T[2, 3] < board_z - 0.01:
        return None
    w = np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T
    c = (w.min(0) + w.max(0)) / 2.0
    T[:2, 3] = xy - c[:2]
    return T


# ---------------------------------------------------------------- 渲染
def without_arm(cfg, bg: dict, base_views: dict[str, CameraView]) -> dict:
    """把背景里停靠的左臂抹掉（换成木板平面），用来评估"拍照前手臂先让开"的效果。"""
    out = dict(bg)
    rng = np.random.default_rng(5)
    for n, v in base_views.items():
        d, c = bg[f"{n}_depth"].copy(), bg[f"{n}_bgr"].copy()
        clean = CameraView(n, v.serial, c, d, v.fx, v.fy, v.cx, v.cy, v.T_left_cam)
        fit = fit_board_plane(clean.unproject(z_min=0.14, z_max=1.5)[0], cfg)
        H, W = d.shape
        vv, uu = np.mgrid[0:H, 0:W]
        ray = np.stack([(uu - v.cx) / v.fx, (vv - v.cy) / v.fy, np.ones((H, W))], -1) @ v.T_left_cam[:3, :3].T
        o = v.T_left_cam[:3, 3]
        t = (fit.c + fit.a * o[0] + fit.b * o[1] - o[2]) / (ray[..., 2] - fit.a * ray[..., 0] - fit.b * ray[..., 1])
        noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.5)
        plane = t + noise / noise.std() * 0.0011
        p = o + t[..., None] * ray
        zone = in_board(p.reshape(-1, 3), cfg, 0.06).reshape(H, W) & (t > 0)
        fill = zone & (~np.isfinite(d) | (d < t - 0.012))
        fill = cv2.dilate(fill.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        d[fill & (t > 0)] = plane[fill & (t > 0)]
        c[fill] = np.median(c[zone & ~fill], axis=0)
        out[f"{n}_depth"], out[f"{n}_bgr"] = d.astype(np.float32), c
    return out


def render_views(cfg, bg: dict, parts_T: list[tuple[list[trimesh.Trimesh], np.ndarray]], base_views: dict[str, CameraView], rng: np.random.Generator,
                 blur_px: float = 5.0, noise_m: float = 0.0011, xy_err_m: float = 0.0015) -> tuple[dict[str, CameraView], list[np.ndarray]]:
    """返回带物体的两台相机画面，以及 cam_high 里每个物体的真实轮廓。"""
    bz = float(cfg.board["surface_z_m"])
    out, masks = {}, []
    for n, v in base_views.items():
        depth, bgr = bg[f"{n}_depth"].copy(), bg[f"{n}_bgr"].copy()
        clean = CameraView(n, v.serial, bgr, depth, v.fx, v.fy, v.cx, v.cy, v.T_left_cam)
        p, _ = clean.unproject(z_min=0.14, z_max=1.5)
        fit = fit_board_plane(p, cfg)
        if fit is None:
            raise RuntimeError(f"{n} 背景拟合不出木板")
        off = np.append(rng.normal(0, xy_err_m, 2), 0.0)
        H, W = depth.shape
        front = np.full((H, W), np.inf)
        shade = np.zeros((H, W), np.float32)
        owner = np.full((H, W), -1)
        for k, (parts, T) in enumerate(parts_T):
            mesh = trimesh.util.concatenate(parts)
            s, fi = trimesh.sample.sample_surface(mesh, 260000, seed=int(rng.integers(1 << 30)))
            nrm = mesh.face_normals[fi] @ T[:3, :3].T
            w = s @ T[:3, :3].T + T[:3, 3]
            w = w + off
            w[:, 2] += fit.a * w[:, 0] + fit.b * w[:, 1] + fit.c - bz   # 放在这台相机"看到的"板面上
            c = (w - v.T_left_cam[:3, 3]) @ v.T_left_cam[:3, :3]
            keep = c[:, 2] > 0.1
            c, nrm = c[keep], nrm[keep]
            u, vv = np.round(c[:, 0] / c[:, 2] * v.fx + v.cx).astype(int), np.round(c[:, 1] / c[:, 2] * v.fy + v.cy).astype(int)
            ok = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
            u, vv, z, nrm = u[ok], vv[ok], c[ok, 2], nrm[ok]
            order = np.argsort(-z)
            closer = z[order] < front[vv[order], u[order]]
            o = order[closer]
            front[vv[o], u[o]] = z[o]
            shade[vv[o], u[o]] = 0.45 + 0.55 * np.clip(nrm[o] @ np.array([0.25, -0.35, 0.9]), 0, 1)
            owner[vv[o], u[o]] = k
        vis = front < np.where(np.isfinite(depth), depth, np.inf) + 0.004
        obj = cv2.morphologyEx((vis & (owner >= 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        fr = np.where(np.isfinite(front) & vis, front, np.nan)
        hole = obj & ~np.isfinite(fr)
        if hole.any():
            med = cv2.dilate(np.where(np.isfinite(fr), fr, 0).astype(np.float32), np.ones((3, 3), np.uint8))
            fr = np.where(hole, med, fr)
        comp = np.where(obj, fr, depth).astype(np.float32)
        # 手臂（离板面 6cm 以上的背景）本来就带着真实的边缘模糊，不再二次抹开
        bg_pts, bg_uv = clean.unproject(z_min=0.14, z_max=1.5)
        arm = np.zeros((H, W), bool)
        tall = in_board(bg_pts, cfg, 0.10) & (fit.height(bg_pts) > 0.06)
        arm[bg_uv[tall, 1], bg_uv[tall, 0]] = True
        arm = (cv2.dilate(arm.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~obj
        good = np.isfinite(comp) & ~arm
        num = cv2.GaussianBlur(np.where(good, comp, 0).astype(np.float32), (0, 0), blur_px)
        den = cv2.GaussianBlur(good.astype(np.float32), (0, 0), blur_px)
        soft = num / np.maximum(den, 1e-3)
        zone = cv2.dilate(obj.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.5)
        noise *= noise_m / noise.std()
        comp = np.where(zone & good, soft, comp) + np.where((obj | zone) & ~arm, noise, 0)
        if n == "cam_high":
            masks = [cv2.morphologyEx(((owner == k) & obj).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0 for k in range(len(parts_T))]
        col = np.array([[60, 60, 200], [180, 120, 40], [60, 160, 60], [40, 170, 210]], np.float32)
        for k in range(len(parts_T)):
            m = (owner == k) & obj
            bgr[m] = np.clip(col[k % 4] * cv2.blur(shade, (3, 3))[m][:, None], 0, 255).astype(np.uint8)
        out[n] = CameraView(n, v.serial, bgr, comp.astype(np.float32), v.fx, v.fy, v.cx, v.cy, v.T_left_cam)
    return out, masks


def true_top_points(parts: list[trimesh.Trimesh], T: np.ndarray, cell: float = 0.0015) -> np.ndarray:
    """从上往下看到的真实表面（每 1.5mm 一格取最高点），相当于完美感知。"""
    s, _ = trimesh.sample.sample_surface(trimesh.util.concatenate(parts), 200000, seed=3)
    w = s @ T[:3, :3].T + T[:3, 3]
    k = np.floor(w[:, :2] / cell).astype(np.int64)
    key = (k[:, 0] - k[:, 0].min()) * 100000 + (k[:, 1] - k[:, 1].min())
    order = np.lexsort((-w[:, 2], key))
    _, first = np.unique(key[order], return_index=True)
    return w[order[first]]


# ---------------------------------------------------------------- 物理判定
class Judge:
    """在 MuJoCo 里真做一遍：直线接近 → 合爪 → 抬起 10 cm，看物体有没有跟着起来。"""

    def __init__(self, parts: list[trimesh.Trimesh], T_obj: np.ndarray, board_z: float) -> None:
        self.m = _model(parts, object_mass(parts), board_z, True)
        self.T = T_obj
        self.obj = self.m.body("obj").id
        self.board = self.m.geom("board").id
        self.finger = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in (self.m.body("fl").id, self.m.body("fr").id)}
        self.objg = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.obj}

    def randomize(self, rng: np.random.Generator) -> None:
        """摩擦、重量、夹持力随机化：真机上这些都不确定，打分公式不能只适应一组参数。"""
        m = self.m
        if not hasattr(self, "_mass0"):
            self._mass0, self._inertia0 = float(m.body_mass[self.obj]), m.body_inertia[self.obj].copy()
        mu = rng.uniform(0.28, 0.65)
        for g in self.finger | self.objg:
            m.geom_friction[g, 0] = mu
        k = rng.uniform(0.6, 1.8)
        m.body_mass[self.obj], m.body_inertia[self.obj] = self._mass0 * k, self._inertia0 * k
        f = rng.uniform(4.0, 9.0)
        m.actuator_forcerange[0] = [-2 * f, 2 * f]

    def run(self, T6: np.ndarray, opening: float, retreat: float = 0.08, err: np.ndarray | None = None) -> dict:
        m, d = self.m, mujoco.MjData(self.m)
        T6 = T6.copy()
        if err is not None:      # 标定误差：平移 (3) + 绕竖直轴转角 (1)
            ca, sa = np.cos(err[3]), np.sin(err[3])
            tip = T6[:3, 3] + 0.143 * T6[:3, 2]
            T6[:3, :3] = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ T6[:3, :3]
            T6[:3, 3] = tip + err[:3] - 0.143 * T6[:3, 2]
        app, q = T6[:3, 2], _quat(T6[:3, :3])
        d.qpos[:3], d.qpos[3:7] = self.T[:3, 3], _quat(self.T[:3, :3])
        start = T6[:3, 3] - retreat * app
        d.qpos[7:10], d.qpos[10:14] = start, q
        d.qpos[14] = d.qpos[15] = opening / 2
        d.ctrl[0] = opening / 2
        hand = m.body("hand").id
        z0 = self.T[2, 3]
        press = pushed = 0.0
        f6 = np.zeros(6)

        def step(n: int, pos0: np.ndarray, pos1: np.ndarray, c0: float, c1: float) -> None:
            nonlocal press
            for i in range(n):
                a = (i + 1) / n
                # 机械臂的柔度：平移约 4 N/mm、最大 60 N，转动约 80 N·m/rad
                des = (1 - a) * pos0 + a * pos1
                f = 4000.0 * (des - d.qpos[7:10]) - 110.0 * (d.qvel[6:9] - (pos1 - pos0) / (n * m.opt.timestep))
                d.xfrc_applied[hand, :3] = f * min(1.0, 60.0 / max(np.linalg.norm(f), 1e-9))
                dq = np.zeros(3)
                mujoco.mju_subQuat(dq, q, d.qpos[10:14])
                Rh = d.xmat[hand].reshape(3, 3)
                d.xfrc_applied[hand, 3:] = Rh @ np.clip(80.0 * dq - 1.2 * d.qvel[9:12], -6.0, 6.0)
                d.ctrl[0] = (1 - a) * c0 + a * c1
                mujoco.mj_step(m, d)
                if i % 10 == 0:
                    tot = 0.0
                    for k in range(d.ncon):
                        c = d.contact[k]
                        if self.board in (c.geom1, c.geom2) and (c.geom1 in self.finger or c.geom2 in self.finger):
                            mujoco.mj_contactForce(m, d, k, f6)
                            tot += abs(f6[0])
                    press = max(press, tot)

        step(350, start, T6[:3, 3], opening / 2, opening / 2)
        step(50, T6[:3, 3], T6[:3, 3], opening / 2, opening / 2)
        pushed = float(np.linalg.norm(d.xpos[self.obj][:2] - self.T[:2, 3]))
        step(450, T6[:3, 3], T6[:3, 3], opening / 2, -0.004)
        held = float(d.qpos[14] + d.qpos[15])
        up = T6[:3, 3] + np.array([0, 0, 0.10])
        step(450, T6[:3, 3], up, -0.004, -0.004)
        step(150, up, up, -0.004, -0.004)
        rise = float(d.xpos[self.obj][2] - z0)
        touch = any((c.geom1 in self.finger and c.geom2 in self.objg) or (c.geom2 in self.finger and c.geom1 in self.objg) for c in (d.contact[k] for k in range(d.ncon)))
        return {"ok": bool(rise > 0.05 and touch), "rise_mm": rise * 1000, "held_mm": held * 1000, "press_n": press, "pushed_mm": pushed * 1000}
