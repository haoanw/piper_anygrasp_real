"""离线仿真：真实空木板背景 + 按标定渲染的物体（带 D435 式边缘模糊与噪声）+ MuJoCo 用真实夹爪网格做抓取。

只用于离线评测，不碰相机和机械臂。物体位姿、夹爪位姿、相机位姿都用木板坐标系（z=0 是木板上表面）。
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import zlib
from pathlib import Path

import cv2
import mujoco
import numpy as np
import trimesh
from scipy.spatial import HalfspaceIntersection, cKDTree

from anygrasp_real import MODELS_DIR
from anygrasp_real import perception as P
from anygrasp_real.cameras import CameraView, load_snapshot
from anygrasp_real.collision import FINGER_ORIGIN_Z, CollisionChecker
from anygrasp_real.config import BenchConfig, apply
from anygrasp_real.kinematics import TIP_Z_M, PiperKinematics
from anygrasp_real.perception import BasketAnalysis, analyze_basket
from anygrasp_real.robot_left import HZ, STOPPED, Moves, OperatorStopped
from anygrasp_real.segment import Outline, candidates, fit_board_plane, in_board

LIVE = Path(os.environ.get("SIM_LIVE", "/home/phl/workspace/piper_anygrasp_real/runs"))          # 真实快照，只读；在别的机器上跑仿真时用环境变量指过去
BASE = Path(__file__).resolve().parent / "sim_base"      # 仿真的底图，跟代码放在一起：一份真机照片，和用很多份照片拼出来的空木板
BASE_PHOTO = BASE / "snapshot"
NAMES = """001_bottle 002_bowl 004_fluted-block 005_french-fries 006_hamburg 018_microphone 019_coaster 020_hammer 021_cup 023_tissue-box 024_scanner 030_drill
032_screwdriver 033_fork 035_apple 039_mug 041_shoe 043_book 045_sand-clock 046_alarm-clock 047_mouse 048_stapler 049_shampoo 050_bell 052_dumbbell 055_small-speaker 057_toycar
058_markpen 059_pencup 068_boxdrink 070_paymentsign 071_can 072_electronicscale 073_rubikscube 074_displaystand 075_bread 077_phone 078_phonestand 079_remotecontrol 080_pillbottle
081_playingcards 082_smallshovel 085_gong 086_woodenblock 092_notebook 093_brush-pen 094_rest 095_glue 099_fan 100_seal 101_milk-tea 105_sauce-can 107_soap 109_hydrating-oil
111_callbell 112_tea-box 113_coffee-box 114_bottle 115_perfume 116_keyboard 117_whiteboard-eraser 118_tooth-paste 119_mini-chalkboard 120_plant""".split()

OBJ_DIR = Path(os.environ.get("SIM_OBJECTS", "/home/phl/workspace/RoboTwin/assets/objects"))
GSO_DIR = Path(__file__).resolve().parents[1] / "assets_web/gso/models"      # 谷歌扫描的 1030 件日用品，下载方法见 README
MIN_HELD_M = 0.0015         # 手指合到这么近还"夹着"的不算抓住：和真机判断夹空的门槛（robot_left.GRIP_LAG_M）一样
GRIP_N = 6.0
# 接触硬度：每 10 N 约陷进去 0.3 mm，像指尖的橡胶垫。MuJoCo 默认的软得多（陷进 2.5 mm），薄片会被挤飞，轻的东西也夹不牢
STIFF = '<default><geom solref="0.005 1"/></default>'
MU_FINGER, MU_BOARD = 0.5, 0.4
RIM_M, TABLE_M = 0.017, 0.042       # 真的木板每边比抓取范围多出这么多；桌面比板面低这么多，出了木板的东西会掉下去


# ---------------------------------------------------------------- 背景
def load_board_views(cfg: BenchConfig, snapshot: Path) -> dict[str, CameraView]:
    """读一份真实快照，相机位姿换到木板坐标系。"""
    return {n: dataclasses.replace(v, T_left_cam=cfg.T_board_left @ v.T_left_cam) for n, v in load_snapshot(cfg, snapshot).items()}


def build_background(cfg: BenchConfig, live_runs: Path = LIVE) -> dict:
    """用多张真实快照拼出没有物体的木板（每个像素取没被物体占据的那些快照）。拼好的那份删掉，就用 live_runs 里的照片重新拼。"""
    out = BASE / "background_v2.npz"
    if out.exists():
        z = np.load(out)
        return {k: z[k] for k in z.files}
    stacks: dict[str, list] = {"cam_high": [], "cam_low": []}
    for d in sorted(live_runs.glob("web_*/snapshot")):
        if d.parent.name[-6:] in ("024000", "024004"):   # 手臂伸在画面里
            continue
        views = load_board_views(cfg, d)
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
@functools.cache
def web_names() -> tuple[list[str], list[str]]:
    """从网上下载的物体：(训练用, 考试用)。考试用的约占两成，永远不参与训练；同一品牌的归在同一边。"""
    names = sorted("gso/" + p.name for p in GSO_DIR.iterdir()) if GSO_DIR.is_dir() else []
    exam = {n for n in names if zlib.crc32(n.split("_")[0].encode()) % 5 == 0}
    return [n for n in names if n not in exam], sorted(exam)


def _load_web(name: str) -> list[trimesh.Trimesh] | None:
    parts = [trimesh.load(f, force="mesh") for f in sorted((GSO_DIR / name.removeprefix("gso/")).glob("model_collision_*.obj"))]
    parts = [m for m in parts if len(m.vertices) >= 4 and np.linalg.svd(m.vertices - m.vertices.mean(0), compute_uv=False)[2] > 1e-6]
    if not parts:
        return None
    c = trimesh.util.concatenate(parts).bounds.mean(axis=0)
    for m in parts:
        m.apply_translation(-c)
    return parts


def load_parts(name: str, variant: int | None = None) -> list[trimesh.Trimesh] | None:
    """读出物体的凸分解碰撞网格（米，z 朝上）。"""
    if name.startswith("gso/"):
        return _load_web(name)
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


def _tube(r0: float, r1: float, h: float, z: float, sides: int = 24) -> trimesh.Trimesh:
    """上下半径不同的柱体（圆台、棱柱），底面在高度 z。"""
    a = np.arange(sides) * 2 * np.pi / sides
    ring = np.column_stack([np.cos(a), np.sin(a)])
    return trimesh.convex.convex_hull(np.vstack([np.column_stack([ring * r0, np.full(sides, z)]), np.column_stack([ring * r1, np.full(sides, z + h)])]))


def _block(size, at=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size)
    m.apply_translation(at)
    return m


MADE_UP = ("box", "cylinder", "prism", "ellipsoid", "frustum", "bottle", "tool", "spoon", "angle", "stone", "cup", "mug", "flat", "flat", "flat", "rod", "rod", "strip", "strip", "strip")


def made_up_object(rng: np.random.Generator, kinds: tuple[str, ...] = MADE_UP) -> tuple[str, list[trimesh.Trimesh]]:
    """程序生成的形状：模型库里没有的东西也要能抓。返回 (名字, 凸块列表)，米，z 朝上。"""
    u = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))       # noqa: E731
    kind = str(rng.choice(kinds))
    if kind == "flat":          # 卡片、硬币、尺子、垫片
        r, t = u(0.010, 0.042), u(0.003, 0.010)
        parts = [_block([u(0.012, 0.085), u(0.03, 0.16), t])] if rng.random() < 0.6 else [_tube(r, r, t, 0.0)]
    elif kind == "strip":       # 垫圈、半个圆环、弯的薄钢片
        r, t = u(0.012, 0.050), u(0.0015, 0.006)
        w, span = min(u(0.004, 0.018), 0.8 * r), 2 * np.pi if rng.random() < 0.3 else rng.uniform(0.8, 5.5)
        a = np.linspace(0.0, span, max(5, int(np.ceil(span / 0.4))) + 1)
        ends = [np.array([[q * np.cos(b), q * np.sin(b), z] for q in (r - w, r) for z in (0.0, t)]) for b in a]
        parts = [trimesh.convex.convex_hull(np.vstack([x, y])) for x, y in zip(ends, ends[1:])]
    elif kind == "rod":         # 笔、筷子、螺丝刀，平躺着
        r = u(0.003, 0.009)
        parts = [_tube(r, r, u(0.06, 0.17), 0.0, int(rng.choice([6, 16])))]
        parts[0].apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    elif kind == "box":
        parts = [_block([u(0.012, 0.085), u(0.012, 0.16), u(0.008, 0.16)])]
    elif kind == "cylinder":
        r = u(0.005, 0.042)
        parts = [_tube(r, r, u(0.008, 0.17), 0.0)]
    elif kind == "prism":
        r = u(0.007, 0.042)
        parts = [_tube(r, r, u(0.008, 0.16), 0.0, int(rng.choice([3, 5, 6, 8])))]
    elif kind == "ellipsoid":
        m = trimesh.creation.icosphere(subdivisions=2)
        m.apply_scale([u(0.010, 0.042), u(0.012, 0.070), u(0.010, 0.045)])
        parts = [m]
    elif kind == "frustum":
        parts = [_tube(u(0.010, 0.042), u(0.008, 0.042), u(0.015, 0.14), 0.0)]
    elif kind == "bottle":
        r, neck, h = u(0.014, 0.040), u(0.006, 0.014), u(0.03, 0.12)
        parts = [_tube(r, r, h, 0.0), _tube(r, neck, u(0.005, 0.03), h)]
        parts.append(_tube(neck, neck, u(0.008, 0.04), parts[1].bounds[1][2]))
    elif kind == "tool":
        w, length = u(0.008, 0.028), u(0.06, 0.15)
        parts = [_block([w, length, w * rng.uniform(0.5, 1.0)]), _block([u(0.02, 0.09), u(0.012, 0.045), u(0.010, 0.040)], (rng.uniform(-0.01, 0.01), length / 2, 0.0))]
    elif kind == "spoon":
        r, length = u(0.012, 0.045), u(0.05, 0.13)
        parts = [_tube(r, r * rng.uniform(1.0, 1.2), u(0.006, 0.025), 0.0), _block([u(0.006, 0.02), length, u(0.005, 0.012)], (0.0, r * 0.8 + length / 2, 0.006))]
    elif kind == "angle":
        t, a, b, h = u(0.008, 0.03), u(0.03, 0.12), u(0.03, 0.10), u(0.01, 0.06)
        parts = [_block([t, a, h]), _block([b, t, h], (b / 2, rng.uniform(-a / 2, a / 2), 0.0))]
    elif kind == "stone":
        parts = [trimesh.convex.convex_hull(rng.normal(size=(int(rng.integers(8, 24)), 3)) * [u(0.008, 0.022), u(0.010, 0.030), u(0.008, 0.022)])]
    else:       # 空心杯子：一圈薄壁加底，可以夹杯沿；mug 再加一个把手
        r, h, t = u(0.020, 0.046), u(0.025, 0.11), rng.uniform(0.002, 0.004)
        a = np.arange(14) * 2 * np.pi / 14
        parts = [_tube(r, r, 0.003, 0.0)]
        for v in a:
            wall = _block([t, 2 * np.pi * r / 14 * 1.08, h], (r - t / 2, 0.0, h / 2))
            wall.apply_transform(trimesh.transformations.rotation_matrix(v, [0, 0, 1]))
            parts.append(wall)
        if kind == "mug":
            d, g = u(0.018, 0.032), 0.007
            parts += [_block([g, g, h * 0.6], (r + d, 0.0, h * 0.5)), _block([d, g, g], (r + d / 2, 0.0, h * 0.2 + g / 2)), _block([d, g, g], (r + d / 2, 0.0, h * 0.8 - g / 2))]
    c = trimesh.util.concatenate(parts).bounds.mean(axis=0)
    for m in parts:
        m.apply_translation(-c)
    return f"made_{kind}", parts


SLOPED = ("combo", "combo", "combo", "wedge", "wedge", "wedge", "ingot", "ingot", "cut", "cut", "cut", "dome", "dome", "pyramid", "cone", "gem", "banana", "mushroom", "carton", "wire", "wire", "frustum", "prism", "stone")


def combo_object(rng: np.random.Generator) -> list[trimesh.Trimesh]:
    """两三截拼成的一件东西：刷子、锤子、勺子、带叶子的胡萝卜、棒棒糖。每一截粗细、形状都不一样。"""
    u = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))       # noqa: E731
    while True:
        parts, end = [], 0.0
        for i in range(int(rng.choice([2, 2, 3]))):
            w, h, length, shape = u(0.007, 0.06), u(0.006, 0.045), u(0.012, 0.10), str(rng.choice(["box", "box", "tube", "ball", "cone"]))
            if shape == "box":
                m = _block([w, length, h])
            elif shape == "ball":
                m = trimesh.creation.icosphere(subdivisions=2)
                m.apply_scale([w / 2, length / 2, h / 2])
            else:
                m = _tube(w / 2, w / 2 * (rng.uniform(0.15, 0.7) if shape == "cone" else 1.0), length, -length / 2)
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2 * rng.choice([-1, 1]), [1, 0, 0]))
            m.apply_translation([rng.uniform(-0.004, 0.004), end + length / 2 - (0.003 if i else 0.0), rng.uniform(-0.004, 0.004)])
            parts.append(m)
            end = float(m.bounds[1][1])
        if 0.035 < end < 0.19:
            c = trimesh.util.concatenate(parts).bounds.mean(axis=0)
            for m in parts:
                m.apply_translation(-c)
            return parts


def sloped_object(rng: np.random.Generator) -> tuple[str, list[trimesh.Trimesh]]:
    """斜面、尖顶、圆顶、削掉一角、弯的东西：两根平行的手指夹上去最容易打滑。

    原来的训练数据里这种形状不到百分之五，打分网络把它们估得太高（躺倒的三棱柱估 91~100 分，横着夹 14 次全滑脱）。"""
    u = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))       # noqa: E731
    hull = trimesh.convex.convex_hull
    kind = str(rng.choice(SLOPED))
    if kind in ("frustum", "prism", "stone"):
        name, parts = made_up_object(rng, (kind,))
        return name, parts
    if kind == "combo":
        return f"made_{kind}", combo_object(rng)
    if kind == "wedge":             # 躺着的三棱柱：屋顶、楔子、巧克力盒
        b, length = u(0.018, 0.085), u(0.015, 0.14)
        h, a = (0.866 * b, 0.5) if rng.random() < 0.35 else (u(0.012, 0.065), float(rng.choice([0.0, 0.5, rng.random()])))
        parts = [hull(np.array([[x, y, z] for y in (0.0, length) for x, z in ((0.0, 0.0), (b, 0.0), (a * b, h))]))]
    elif kind == "ingot":           # 上小下大的块：肥皂、金锭、底座
        w, length, h = u(0.022, 0.085), u(0.03, 0.14), u(0.012, 0.07)
        sx, sy, ox, oy = *rng.uniform(0.25, 0.92, 2), *rng.uniform(-0.3, 0.3, 2)
        low = np.array([[x * w / 2, y * length / 2, 0.0] for x in (-1, 1) for y in (-1, 1)])
        top = np.array([[(x * sx + ox * (1 - sx)) * w / 2, (y * sy + oy * (1 - sy)) * length / 2, h] for x in (-1, 1) for y in (-1, 1)])
        parts = [hull(np.vstack([low, top]))]
    elif kind == "cut":             # 盒子随便削掉几刀
        half = np.array([u(0.02, 0.085), u(0.025, 0.14), u(0.015, 0.09)]) / 2.0
        faces = [np.append(s * np.eye(3)[i], -half[i]) for i in range(3) for s in (-1, 1)]
        for _ in range(int(rng.integers(1, 5))):
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            faces.append(np.append(n, -float(np.abs(n) @ half) * rng.uniform(0.35, 0.85)))
        parts = [hull(HalfspaceIntersection(np.array(faces), np.zeros(3)).intersections)]
    elif kind == "dome":            # 半个球、半个蛋、鼠标：下面平、上面圆
        v = trimesh.creation.icosphere(subdivisions=2).vertices
        parts = [hull(np.maximum(v, [-1.0, -1.0, 0.0]) * [u(0.012, 0.042), u(0.014, 0.065), u(0.010, 0.050)])]
    elif kind == "pyramid":
        n, r = int(rng.integers(3, 8)), u(0.012, 0.045)
        a = (np.arange(n) + rng.uniform(-0.2, 0.2, n)) * 2 * np.pi / n
        parts = [hull(np.vstack([np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(n)]), [[*(rng.uniform(-0.4, 0.4, 2) * r), u(0.012, 0.09)]]]))]
    elif kind == "cone":            # 胡萝卜、路锥
        parts = [_tube(u(0.010, 0.040), u(0.0006, 0.006), u(0.03, 0.16), 0.0)]
    elif kind == "gem":             # 有棱有角的石头，比 stone 圆一些、大一些
        v = rng.normal(size=(int(rng.integers(10, 40)), 3))
        parts = [hull(v / np.linalg.norm(v, axis=1, keepdims=True) * [u(0.010, 0.042), u(0.012, 0.065), u(0.010, 0.042)])]
    elif kind == "mushroom":
        r, h, v = u(0.005, 0.015), u(0.012, 0.050), trimesh.creation.icosphere(subdivisions=2).vertices
        cap = u(0.014, 0.040)
        parts = [_tube(r, r * rng.uniform(0.8, 1.1), h, 0.0), hull(np.maximum(v, [-1.0, -1.0, 0.0]) * [cap, cap, u(0.008, 0.032)] + [0.0, 0.0, h])]
    elif kind == "carton":          # 盒子上面一个屋顶：牛奶盒、小房子
        w, length, h = u(0.022, 0.075), u(0.025, 0.09), u(0.015, 0.10)
        ridge = [[x * w / 2, y * length / 2, h] for x in (-1, 1) for y in (-1, 1)] + [[0.0, y * length / 2, h + w * rng.uniform(0.25, 0.8)] for y in (-1, 1)]
        parts = [_block([w, length, h], (0.0, 0.0, h / 2)), hull(np.array(ridge))]
    else:                           # 弯的：香蕉（粗、两头细），线、眼镜腿、扳手（细）
        fat = kind == "banana"
        n = int(rng.integers(5, 9))
        r = u(0.007, 0.018) if fat else u(0.0016, 0.005)
        turn = np.full(n, rng.uniform(0.10, 0.38)) if fat else rng.normal(0.0, 0.45, n)
        step = u(0.012, 0.022) if fat else u(0.012, 0.026)
        way = np.cumsum(turn)
        mid = np.vstack([np.zeros(2), np.cumsum(step * np.column_stack([np.cos(way), np.sin(way)]), axis=0)])
        rad = r * (1.0 - 0.55 * np.abs(np.linspace(-1, 1, n + 1)) ** 2.5) if fat else np.full(n + 1, r)
        way, a = np.append(way[0], way), np.arange(10) * 2 * np.pi / 10
        rings = [np.column_stack([m[0] - q * np.sin(w) * np.cos(a), m[1] + q * np.cos(w) * np.cos(a), q * np.sin(a)]) for m, q, w in zip(mid, rad, way)]
        parts = [hull(np.vstack([x, y])) for x, y in zip(rings, rings[1:])]
    c = trimesh.util.concatenate(parts).bounds.mean(axis=0)
    for m in parts:
        m.apply_translation(-c)
    return f"made_{kind}", parts


def desk_object(rng: np.random.Generator) -> tuple[str, list[trimesh.Trimesh]]:
    """个头和真机木板上的东西差不多的：遥控器、小罐子、充电头、黑盒子、鸡蛋、盘子。

    2026-12-24 晚上真机抓过 81 次：高 7~86 mm，一半不到 33 mm；短边多在 30~75 mm，长边 35~175 mm。
    """
    while True:
        name, parts = made_up_object(rng, ("box", "box", "box", "cylinder", "cylinder", "cylinder", "prism", "ellipsoid", "bottle", "tool", "flat"))
        size = np.ptp(np.concatenate([p.vertices for p in parts]), axis=0)
        a, b, c = np.sort(size)
        if 0.007 < a < 0.055 and 0.022 < b < 0.080 and 0.035 < c < 0.175:
            if (k := int(np.argmin(size))) != 2:          # 先放平：最矮的一面朝上
                for p in parts:
                    p.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [k == 1, k == 0, 0]))
            return name, parts


def random_object(rng: np.random.Generator, exam: bool = False) -> tuple[str, list[trimesh.Trimesh] | None]:
    """随机一个夹爪夹得下的物体：网上下载的占一半，本机模型库和程序生成的形状各占四分之一。exam=True 时只出考试用的物体。

    大小随机变 ±20%（考试时 ±10%）。中间那条边超过 85mm 的，平放时哪个方向都夹不下，缩小到夹得下为止；
    训练时留一成不缩，让网络也见过夹不住的，以及只能夹边沿的大碗、大盘。"""
    if os.environ.get("SHAPES") == "sloped" and rng.random() < 0.5:         # 专门补斜面：一半是斜的，另一半照旧
        return sloped_object(rng)
    train, test = web_names()
    u = rng.random()
    if exam:
        name = str(rng.choice(test))
    elif u < 0.25:
        name, parts = made_up_object(rng)
        return name, None if np.ptp(trimesh.util.concatenate(parts).bounds, axis=0).max() > 0.21 else parts
    else:
        name = str(rng.choice(NAMES if u < 0.5 or not train else train))
    parts = load_parts(name, int(rng.integers(0, 6)))
    if not parts:
        return name, None
    size = np.sort(np.ptp(trimesh.util.concatenate(parts).bounds, axis=0))
    k = rng.uniform(0.9, 1.1) if exam else rng.uniform(0.8, 1.2)
    if size[1] * k > 0.085 and (exam or rng.random() < 0.9):
        k = rng.uniform(0.035, 0.085) / size[1]
    if size[2] * k > 0.21:
        k = rng.uniform(0.09, 0.20) / size[2]
    for m in parts:
        m.apply_scale(k)
    return name, parts


def random_spot(rng: np.random.Generator) -> np.ndarray:
    """木板上随机一个位置（木板坐标系，物体中心）。"""
    return rng.uniform([0.20, -0.08], [0.39, 0.09])


def rim_spot(cfg: BenchConfig, rng: np.random.Generator, v: np.ndarray) -> np.ndarray | None:
    """把放稳的物体挪到木板边上，返回水平挪多少；放不住时返回 None。v: 物体的顶点（木板坐标系）。

    离边最近的那一侧，从伸出木板 20 mm 到离边 35 mm。木板左边（y 大的一侧）有一条拍不到，放得多一些：真机上常有东西在那里只露出半截。"""
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    lo, hi = np.array([x0, y0]) - RIM_M, np.array([x1, y1]) + RIM_M
    a, b, mid = v[:, :2].min(0), v[:, :2].max(0), (v[:, :2].min(0) + v[:, :2].max(0)) / 2.0
    side = int(rng.choice(4, p=[0.2, 0.2, 0.15, 0.45]))          # x 小、x 大、y 小、y 大
    k, high, gap = side // 2, side % 2 == 1, rng.uniform(-0.020, 0.035)
    to = rng.uniform(lo + 0.02, hi - 0.02)
    to[k] = hi[k] - gap - (b - mid)[k] if high else lo[k] + gap + (mid - a)[k]
    return to - mid if (to > lo + 0.006).all() and (to < hi - 0.006).all() else None


def random_error(rng: np.random.Generator) -> np.ndarray:
    """一次抓取的随机误差：标定、识别和手臂加在一起，水平 3 mm、高度 2 mm、转角 2°（标准差）。"""
    return np.append(rng.normal(0, [0.003, 0.003, 0.002]), rng.normal(0, np.radians(2.0)))


def is_cut(mask: np.ndarray) -> bool:
    """物体的轮廓有没有碰到画面边缘，也就是有一部分在画面外。"""
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def jitter_masks(masks: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """SAM 的轮廓不会完全准。真实照片上和彩色边缘比过：大多重合，差的时候在 -1 到 +2 像素之间。"""
    out = []
    for m in masks:
        n = int(rng.choice([-1, 0, 0, 0, 1, 2]))
        out.append((cv2.dilate if n > 0 else cv2.erode)(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=abs(n)) > 0 if n and m.sum() > 400 else m)
    return out


def use_outlines(masks) -> None:
    """不跑 SAM，也不用挑：认物体时直接用这些轮廓。被手臂挡住的、不在木板上的照样会去掉。

    masks: 一组轮廓；画面一直在变的话给一个函数，每次认之前现取。
    """
    now = masks if callable(masks) else lambda: masks
    P.sam_outlines = lambda *_, **__: [Outline(m, 1.0, 1.0, (0, 1, 0)) for m in now() if m.sum() >= 50]

    def pick(view, cfg, found, height, blocked):
        got = sorted((o.mask for o in candidates(view, cfg, found, height, blocked).outlines), key=lambda m: -m.sum())
        return got, [False] * len(got)

    P.split_objects = pick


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


def _gripper() -> tuple[dict[str, bytes], dict[str, list[str]]]:
    global _GRIP
    if _GRIP is None:
        _GRIP = _gripper_assets()
    return _GRIP


def _hand(mu: float, grip_n: float) -> tuple[str, str, str]:
    """夹爪：两指联动，每指 grip_n 牛。返回 (网格, 手的零件, 联动和驱动)。"""
    _, names = _gripper()
    geo = lambda key: "".join(f'<geom type="mesh" mesh="{n}" mass="0.02" friction="{mu} 0.01 0.0005" condim="4" contype="2" conaffinity="1"/>' for n in names[key])  # noqa: E731
    finger = lambda key, joint, y: f'<body name="{key}" gravcomp="1"><joint name="{joint}" type="slide" axis="0 {y} 0" range="0 0.05" limited="true" damping="20"/>{geo(key)}</body>'  # noqa: E731
    return (
        "".join(f'<mesh name="{n}" file="{n}.stl"/>' for v in names.values() for n in v),
        geo("palm") + finger("fl", "jl", 1) + finger("fr", "jr", -1),
        f'<equality><joint joint1="jl" joint2="jr" solref="0.004 1"/></equality><actuator><position name="g" joint="jl" kp="6000" dampratio="1" forcerange="-{2 * grip_n} {2 * grip_n}"/></actuator>',
    )


def _object_geoms(name: str, parts: list[trimesh.Trimesh], mass: float, mu: float) -> str:
    return "".join(f'<geom type="mesh" mesh="{name}{i}" mass="{mass / len(parts):.6f}" friction="{mu} 0.01 0.0005" condim="4" group="1"/>' for i in range(len(parts)))


OPTIONS = '<compiler angle="radian"/><option timestep="0.002" cone="elliptic" impratio="20" noslip_iterations="10" integrator="implicitfast"><flag multiccd="enable"/></option>' + STIFF


def _model(parts: list[trimesh.Trimesh], mass: float, with_gripper: bool) -> mujoco.MjModel:
    assets = {f"o{i}.stl": _stl(m) for i, m in enumerate(parts)}
    meshes = "".join(f'<mesh name="o{i}" file="o{i}.stl"/>' for i in range(len(parts)))
    hand = drive = ""
    if with_gripper:
        assets.update(_gripper()[0])
        more, body, drive = _hand(MU_FINGER, GRIP_N)
        meshes += more
        hand = f'<body name="hand" pos="0 0 1" gravcomp="1"><freejoint/>{body}</body>'
    xml = f'''<mujoco>{OPTIONS}<asset>{meshes}</asset><worldbody>
    <geom name="board" type="box" size="0.6 0.6 0.05" pos="0.3 0 -0.05" friction="{MU_BOARD} 0.01 0.0005" contype="1" conaffinity="3"/>
    <body name="obj" pos="0.3 0 0.3"><freejoint name="oj"/>{_object_geoms("o", parts, mass, MU_FINGER)}</body>{hand}</worldbody>{drive}
    <size memory="60M"/></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml, assets)


def _board_geoms(cfg: BenchConfig) -> str:
    """真实大小的木板，和它下面的桌面。"""
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    rough = f'friction="{MU_BOARD} 0.01 0.0005" contype="1" conaffinity="3"'
    return (f'<geom name="board" type="box" size="{(x1 - x0) / 2 + RIM_M:.4f} {(y1 - y0) / 2 + RIM_M:.4f} {TABLE_M / 2}" pos="{(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {-TABLE_M / 2}" {rough}/>'
            f'<geom name="table" type="box" size="12 12 0.05" pos="0 0 {-TABLE_M - 0.05}" {rough}/>')


def on_board(cfg: BenchConfig, xy: np.ndarray) -> bool:
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    return bool(x0 - RIM_M < xy[0] < x1 + RIM_M and y0 - RIM_M < xy[1] < y1 + RIM_M)


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


def object_mass(parts: list[trimesh.Trimesh]) -> float:
    vol = sum(abs(m.convex_hull.volume) for m in parts)
    return float(np.clip(vol * 350.0, 0.02, 0.20))


def settle(parts: list[trimesh.Trimesh], rng: np.random.Generator, xy: np.ndarray, lay: bool) -> np.ndarray | None:
    """物体自然放稳后的位姿（4x4），平移到木板上的 xy。lay=True 时先放倒再松手。"""
    m = _model(parts, object_mass(parts), False)
    d = mujoco.MjData(m)
    R = trimesh.transformations.euler_matrix(np.pi / 2 if lay else 0.0, 0.0, rng.uniform(0, 2 * np.pi), "sxyz")[:3, :3]
    R = trimesh.transformations.rotation_matrix(rng.uniform(0, 2 * np.pi), [0, 0, 1])[:3, :3] @ R
    v = np.concatenate([p.vertices for p in parts]) @ R.T
    d.qpos[:3] = [0.3, 0.0, 0.004 - v[:, 2].min()]
    d.qpos[3:7] = _quat(R)
    for _ in range(1500):
        mujoco.mj_step(m, d)
    if np.abs(d.qvel).max() > 0.05:
        for _ in range(1500):
            mujoco.mj_step(m, d)
    T = np.eye(4)
    T[:3, :3] = d.xmat[1 + 0].reshape(3, 3) if m.body("obj").id == 1 else d.xmat[m.body("obj").id].reshape(3, 3)
    T[:3, 3] = d.xpos[m.body("obj").id]
    if not np.isfinite(T).all() or T[2, 3] < -0.01:
        return None
    w = np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T
    c = (w.min(0) + w.max(0)) / 2.0
    T[:2, 3] = xy - c[:2]
    return T


def heap(cfg: BenchConfig, things: list[list[trimesh.Trimesh]], rng: np.random.Generator, xy: np.ndarray, radius: float) -> list[np.ndarray] | None:
    """把几个物体一个接一个倒进一个圆筒里，再把圆筒拿掉，让它们自己塌成一堆。返回每个物体放稳后的位姿；有掉下木板的就返回 None。"""
    assets, meshes, bodies, n = {}, "", "", len(things)
    for j, parts in enumerate(things):
        assets.update({f"o{j}_{i}.stl": _stl(p) for i, p in enumerate(parts)})
        meshes += "".join(f'<mesh name="o{j}_{i}" file="o{j}_{i}.stl"/>' for i in range(len(parts)))
        bodies += f'<body name="obj{j}" pos="{j} 9 1"><freejoint name="oj{j}"/>{_object_geoms(f"o{j}_", parts, object_mass(parts), 0.45)}</body>'
    wall = "".join(f'<geom name="w{k}" type="box" size="0.01 {np.pi * radius / 16 * 1.15:.4f} 1.0" pos="{xy[0] + (radius + 0.01) * np.cos(a):.4f} {xy[1] + (radius + 0.01) * np.sin(a):.4f} 1.0" euler="0 0 {a:.4f}" contype="1" conaffinity="3"/>'
                   for k, a in enumerate(np.arange(16) * np.pi / 8))
    m = mujoco.MjModel.from_xml_string(f'''<mujoco>{OPTIONS}<asset>{meshes}</asset><worldbody>
        {_board_geoms(cfg)}{wall}{bodies}</worldbody><size memory="160M"/></mujoco>''', assets)
    d, dt = mujoco.MjData(m), m.opt.timestep
    adr, dof = ([int(getattr(m.joint(f"oj{j}"), k)[0]) for j in range(n)] for k in ("qposadr", "dofadr"))
    for j, parts in enumerate(things):
        R = trimesh.transformations.random_rotation_matrix(rng.random(3))[:3, :3]
        v = np.concatenate([p.vertices for p in parts]) @ R.T
        c = (v.min(0) + v.max(0)) / 2.0
        d.qpos[adr[j] : adr[j] + 3] = [*(xy + rng.normal(0, 0.012, 2) - c[:2]), 0.03 + 0.17 * j - v[:, 2].min()]
        d.qpos[adr[j] + 3 : adr[j] + 7] = _quat(R)
    for _ in range(int(2.2 / dt)):
        mujoco.mj_step(m, d)
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith("w"):
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
    for k in range(int(3.0 / dt)):
        mujoco.mj_step(m, d)
        if k * dt > 0.6 and float(np.abs(d.qvel).max()) < 0.03:
            break
    out = []
    for j, parts in enumerate(things):
        T, b = np.eye(4), m.body(f"obj{j}").id
        T[:3, :3], T[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
        if not np.isfinite(T).all() or T[2, 3] < 0.0 or not on_board(cfg, T[:2, 3]):
            return None
        out.append(T)
    return out


# ---------------------------------------------------------------- 渲染
def without_arm(cfg, bg: dict, base_views: dict[str, CameraView]) -> dict:
    """把背景里停靠的左臂抹掉：木板上方的换成木板平面，木板外的当作没有深度。"""
    arm = cKDTree(apply(cfg.T_board_left, CollisionChecker(cfg, PiperKinematics(cfg.left_arm)).all_arm_cloud(cfg.left_arm.park)))
    out = dict(bg)
    rng = np.random.default_rng(5)
    for n, v in base_views.items():
        d, c = bg[f"{n}_depth"].copy(), bg[f"{n}_bgr"].copy()
        clean = CameraView(n, v.serial, c, d, v.fx, v.fy, v.cx, v.cy, v.T_left_cam)
        pts, uv = clean.unproject(z_min=0.14, z_max=1.5)
        fit = fit_board_plane(pts, cfg)
        ghost = np.zeros(d.shape, dtype=np.uint8)
        k = arm.query(pts, distance_upper_bound=0.045)[0] < 0.045
        ghost[uv[k, 1], uv[k, 0]] = 1
        ghost = cv2.dilate(ghost, np.ones((15, 15), np.uint8)) > 0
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
        d[ghost] = np.nan
        d[fill & (t > 0)] = plane[fill & (t > 0)]
        c[fill] = np.median(c[zone & ~fill], axis=0)
        out[f"{n}_depth"], out[f"{n}_bgr"] = d.astype(np.float32), c
    return out


def _nearer(depth: np.ndarray, up: int, left: int) -> np.ndarray:
    """近处的物体在画面里往上胖 up 像素、往左胖 left 像素。"""
    return cv2.erode(depth.astype(np.float32), np.ones((up + 1, left + 1), np.uint8), anchor=(0, 0))


def _steep_edges(depth: np.ndarray, obj: np.ndarray, down: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """高物体的边缘不模糊，但会往外胖一圈。返回 (胖出来的深度图, 每个像素离这种陡边有多近 0~1)。数值见 segment.DEPTH_BLUR_PX 的说明。

    down: 视线往下的分量，用来把沿视线的深度差换成高度差。
    """
    d = depth.astype(np.float32)
    one = np.ones((3, 3), np.uint8)
    step = cv2.dilate(d, one) - cv2.erode(d, one)
    edge = (step * down > rng.uniform(0.040, 0.058)) & (cv2.dilate(obj.astype(np.uint8), one) > 0)
    up, left = int(rng.choice([1, 2, 2, 3])), int(rng.integers(2, 8))
    fat = _nearer(d, up, left)
    near = cv2.dilate(edge.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)
    return fat, cv2.GaussianBlur(near, (0, 0), 1.5)


def _paint(parts: list[trimesh.Trimesh], s: np.ndarray, look: int, part: np.ndarray | None = None) -> np.ndarray:
    """表面每个点的颜色 (N, 3)（BGR）。同一个物体每张照片都一样；look 换一个，花色就换一种。

    三分之一是纯色，其余带色带、色块、标签或者印的字：真的东西大多是花的，认轮廓时不能一见颜色变了就当成两样东西。
    part: 每个点属于第几个部件。两到五个部件的东西，多半一个部件一种颜色：刷子的柄和毛、蘑菇的帽和杆。
    """
    r = np.random.default_rng([look, sum(len(p.faces) for p in parts), int(1e6 * np.abs(parts[0].bounds).sum())])
    # 有的场景里大多是同一类颜色：纸箱和木头、金属和白色、黑色
    mood = {1: ((8, 25), (30, 150), (80, 215)), 2: ((0, 180), (0, 30), (70, 245)), 3: ((0, 180), (0, 120), (12, 65))}.get(look % 6)

    def tone() -> np.ndarray:
        h, s, v = mood if mood is not None and r.random() < 0.75 else ((0, 180), (0, 230), (45, 250))
        return cv2.cvtColor(np.uint8([[[r.integers(*h), r.integers(*s), r.integers(*v)]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

    lo, size = s.min(0), np.maximum(np.ptp(s, axis=0), 1e-4)
    t, base = (s - lo) / size, tone()
    out = np.tile(base, (len(s), 1))
    kind = r.random()
    if part is not None and 2 <= len(parts) <= 5 and r.random() < 0.7:
        out = np.stack([tone() for _ in parts])[part]
        kind = 0.0 if kind < 0.7 else kind              # 有的上面再贴张标签
    if kind < 0.35:
        pass
    elif kind < 0.55:                                   # 沿一个方向一截一截的颜色
        k = np.searchsorted(np.sort(r.uniform(0.08, 0.92, int(r.integers(1, 5)))), t[:, int(r.integers(3))])
        out = np.stack([base if i % 2 == 0 else tone() for i in range(6)])[k]
    elif kind < 0.70:                                   # 一块一块的颜色
        n = int(r.integers(3, 9))
        k = np.argmin(((t[:, None] - r.uniform(0, 1, (n, 3))) ** 2).sum(-1), axis=1)
        out = np.stack([tone() for _ in range(3)])[k % 3]
    else:                                               # 一两张标签，多半印着几行字
        for _ in range(int(r.integers(1, 3))):
            at, half = t[int(r.integers(len(t)))], r.uniform(0.12, 0.45, 3)
            on = np.all(np.abs(t - at) < half, axis=1)
            out[on] = tone() if r.random() < 0.5 else np.float32([235, 235, 235]) * r.uniform(0.75, 1.0)
            if r.random() < 0.7:
                a, b = r.permutation(3)[:2]
                rows, words = r.integers(3, 9), r.integers(5, 14)
                ink = on & (np.sin(t[:, a] * rows * 2 * np.pi) > 0.1) & (np.sin(t[:, b] * words * 2 * np.pi + 3 * np.sin(t[:, a] * 17)) > -0.3)
                out[ink] = tone() * 0.6
    return out.astype(np.float32)


_skins: dict[int, tuple] = {}


def _skin(parts: list[trimesh.Trimesh], seed: int | None, look: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """物体表面的采样点、法向、颜色。seed 是 None 时每次都用同一批点，算过一次就存着。"""
    if seed is None and id(parts) in _skins and _skins[id(parts)][1] == look:
        return _skins[id(parts)][2:]
    mesh = trimesh.util.concatenate(parts)
    s, fi = trimesh.sample.sample_surface(mesh, 200000, seed=len(mesh.faces) if seed is None else seed)
    s = np.asarray(s)
    part = np.repeat(np.arange(len(parts)), [len(p.faces) for p in parts])[fi]
    got = (parts, look, s, np.asarray(mesh.face_normals[fi]), _paint(parts, s, look, part))
    if seed is None:
        if len(_skins) > 30:
            _skins.clear()
        _skins[id(parts)] = got
    return got[2:]


def _shadow(pts: np.ndarray, tops: np.ndarray, sun: np.ndarray, spread: float, rng: np.random.Generator, cell: float = 0.004) -> np.ndarray:
    """这些点有多暗 (N,) 0~1：旁边高的东西挡住了多少光。tops: 所有物体表面的点；sun: 光从哪边来（单位向量）。"""
    if not len(pts):                    # 只剩手里夹着的那个，它又在竹篮上方：照片里没有它的影子
        return np.zeros(0, np.float32)
    lo = np.minimum(pts[:, :2].min(0), tops[:, :2].min(0)) - 0.01
    shape = np.ceil((np.maximum(pts[:, :2].max(0), tops[:, :2].max(0)) + 0.01 - lo) / cell).astype(int) + 1
    H = np.zeros(shape, np.float32)
    np.maximum.at(H, tuple(((tops[:, :2] - lo) / cell).astype(int).T), tops[:, 2].astype(np.float32))
    H, dark, n = cv2.morphologyEx(H, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), np.zeros(len(pts), np.float32), 6
    for _ in range(n):                                  # 灯有大小，影子的边是虚的
        d = sun + rng.normal(0, spread, 3)
        d /= max(1e-6, float(np.linalg.norm(d[:2])))
        hit = np.zeros(len(pts), bool)
        for k in np.geomspace(0.006, 0.15, 12):
            q = pts + k * d
            ij = ((q[:, :2] - lo) / cell).astype(int)
            on = np.all((ij >= 0) & (ij < shape), axis=1)
            hit[on] |= H[tuple(ij[on].T)] > q[on, 2] + 0.003
        dark += hit / n
    return dark


def render_views(cfg, bg: dict, parts_T: list[tuple[list[trimesh.Trimesh], np.ndarray]], base_views: dict[str, CameraView], rng: np.random.Generator,
                 blur_px: float = 5.0, noise_m: float = 0.0011, xy_err_m: float = 0.0015, scene: int | None = None) -> tuple[dict[str, CameraView], list[np.ndarray]]:
    """返回带物体的两台相机画面，以及 cam_high 里每个物体的真实轮廓。

    scene: 场景编号。给了的话，对准误差、边缘往哪胖这些系统误差在同一个场景的每张照片里都一样（真机就是这样），只有噪声每张不同。
    """
    if not parts_T:
        return {n: dataclasses.replace(v, depth_m=bg[f"{n}_depth"].copy(), rgb_bgr=bg[f"{n}_bgr"].copy()) for n, v in base_views.items()}, []
    out, masks = {}, []
    lamp = np.random.default_rng(int(rng.integers(1 << 30)) if scene is None else [scene, 9])       # 灯光、花色在同一个场景里也不变
    look, sun = int(lamp.integers(1 << 30)), np.array([0.25, -0.35, 0.9]) + lamp.normal(0, 0.2, 3)
    sun[2] = max(sun[2], 0.5)
    sun, ambient, depth_of_shade, spread = sun / np.linalg.norm(sun), lamp.uniform(0.35, 0.60), lamp.uniform(0.10, 0.50), lamp.uniform(0.05, 0.30)
    tops = np.vstack([_skin(p, None, look)[0][::60] @ T[:3, :3].T + T[:3, 3] for p, T in parts_T])
    for cam, (n, v) in enumerate(base_views.items()):
        same = rng if scene is None else np.random.default_rng([scene, cam])
        depth, bgr = bg[f"{n}_depth"].copy(), bg[f"{n}_bgr"].copy()
        clean = CameraView(n, v.serial, bgr, depth, v.fx, v.fy, v.cx, v.cy, v.T_left_cam)
        p, _ = clean.unproject(z_min=0.14, z_max=1.5)
        fit = fit_board_plane(p, cfg)
        if fit is None:
            raise RuntimeError(f"{n} 背景拟合不出木板")
        off = np.append(same.normal(0, xy_err_m, 2), 0.0)
        H, W = depth.shape
        front = np.full((H, W), np.inf)
        shade, colour = np.zeros((H, W), np.float32), np.zeros((H, W, 3), np.float32)
        owner = np.full((H, W), -1)
        for k, (parts, T) in enumerate(parts_T):
            s, nrm, paint = _skin(parts, None, look)
            nrm = nrm @ T[:3, :3].T
            w = s @ T[:3, :3].T + T[:3, 3]
            w = w + off
            w[:, 2] += fit.a * w[:, 0] + fit.b * w[:, 1] + fit.c   # 放在这台相机"看到的"板面上
            c = (w - v.T_left_cam[:3, 3]) @ v.T_left_cam[:3, :3]
            keep = c[:, 2] > 0.1
            c, nrm, paint = c[keep], nrm[keep], paint[keep]
            u, vv = np.round(c[:, 0] / c[:, 2] * v.fx + v.cx).astype(int), np.round(c[:, 1] / c[:, 2] * v.fy + v.cy).astype(int)
            ok = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
            u, vv, z, nrm, paint = u[ok], vv[ok], c[ok, 2], nrm[ok], paint[ok]
            order = np.argsort(-z)
            closer = z[order] < front[vv[order], u[order]]
            o = order[closer]
            front[vv[o], u[o]] = z[o]
            shade[vv[o], u[o]] = ambient + (1.0 - ambient) * np.clip(nrm[o] @ sun, 0, 1)
            colour[vv[o], u[o]] = paint[o]
            owner[vv[o], u[o]] = k
        # 采样点有疏有密：个别像素没落到点，露出了后面的东西，拿旁边的补上
        around = cv2.medianBlur(np.where(np.isfinite(front), front, 9.0).astype(np.float32), 3)
        leak = (around < 8.0) & (front > around + 0.006)
        if leak.any():
            _, lab = cv2.distanceTransformWithLabels(leak.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            at = np.zeros(int(lab.max()) + 1, np.int64)
            at[lab[~leak]] = np.flatnonzero(~leak)
            for a in (front, shade, owner, colour):
                a.reshape(H * W, -1)[leak.ravel()] = a.reshape(H * W, -1)[at[lab[leak]]]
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
        blur = lambda d: cv2.GaussianBlur(np.where(good, d, 0).astype(np.float32), (0, 0), blur_px) / np.maximum(cv2.GaussianBlur(good.astype(np.float32), (0, 0), blur_px), 1e-3)     # noqa: E731
        solid = np.where(good, comp, blur(comp))
        # 模糊的边也不正好在轮廓上：实测往上偏 0~3 像素、往左偏 0~4 像素
        soft = blur(_nearer(solid, int(same.integers(0, 4)), int(same.integers(0, 5))))
        fat, steep = _steep_edges(solid, obj, abs(float(v.T_left_cam[2, 2])), same)
        soft = steep * fat + (1.0 - steep) * soft
        zone = cv2.dilate(obj.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.5)
        noise *= noise_m / noise.std()
        comp = np.where(zone & good, soft, comp) + np.where((obj | zone) & ~arm, noise, 0)
        if n == "cam_high":
            masks = [cv2.morphologyEx(((owner == k) & obj).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0 for k in range(len(parts_T))]
        mine = obj & (owner >= 0)
        n_near = np.maximum(cv2.blur(mine.astype(np.float32), (3, 3)), 1e-3)
        bgr[mine] = np.clip((cv2.blur(colour * mine[..., None], (3, 3)) / n_near[..., None] * (cv2.blur(shade * mine, (3, 3)) / n_near)[..., None])[mine], 0, 255).astype(np.uint8)
        # 影子：落在木板上，也落在旁边矮的东西上
        half = CameraView(n, v.serial, bgr[::2, ::2], np.where(obj, fr, depth)[::2, ::2].astype(np.float32), v.fx / 2, v.fy / 2, v.cx / 2, v.cy / 2, v.T_left_cam)
        q, uv = half.unproject(z_min=0.14, z_max=1.5)
        q = q - off
        q[:, 2] -= fit.a * q[:, 0] + fit.b * q[:, 1] + fit.c
        near = np.all((q > tops.min(0) - 0.15) & (q < tops.max(0) + [0.15, 0.15, 0.01]), axis=1) & ~arm[uv[:, 1] * 2, uv[:, 0] * 2]
        dark = np.zeros((half.depth_m.shape), np.float32)
        dark[uv[near, 1], uv[near, 0]] = _shadow(q[near], tops, sun, spread, np.random.default_rng(look + cam))
        dark = cv2.GaussianBlur(cv2.resize(dark, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 1.2)
        bgr = np.clip(bgr * (1.0 - depth_of_shade * dark)[..., None], 0, 255).astype(np.uint8)
        out[n] = CameraView(n, v.serial, bgr, comp.astype(np.float32), v.fx, v.fy, v.cx, v.cy, v.T_left_cam)
    return out, masks


def paint_gripper(views: dict[str, CameraView], T_board_link6: np.ndarray, opening_m: float, wrist_camera: np.ndarray, rng: np.random.Generator) -> None:
    """把黑色的夹爪和挡在它上面的手腕相机画进彩色照片（深度不管）。边缘随机胀缩半个像素左右，和真照片一样不会和模型严丝合缝。"""
    from anygrasp_real.gripper_view import _parts

    for v in views.values():
        big, shown = np.zeros((v.rgb_bgr.shape[0] * 4, v.rgb_bgr.shape[1] * 4), np.uint8), v.rgb_bgr.shape[1::-1]
        at = lambda p, v=v: np.round((v.project(p @ T_board_link6[:3, :3].T + T_board_link6[:3, 3]) + 0.5) * 4 - 0.5)       # noqa: E731
        for vert, face, _, move in _parts():
            for tri in at(vert + move * opening_m)[face].astype(np.int32):
                if (np.abs(tri) < 32000).all():
                    cv2.fillConvexPoly(big, tri, 255)
        n = int(rng.integers(-3, 4))
        if n:
            big = (cv2.dilate if n > 0 else cv2.erode)(big, np.ones((3, 3), np.uint8), iterations=abs(n))
        box = cv2.fillConvexPoly(np.zeros_like(big), cv2.convexHull(at(wrist_camera).astype(np.int32)), 255)
        for m, tone in ((big, 35), (box, 165)):
            a = cv2.GaussianBlur(cv2.resize(m, shown, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0, (0, 0), 0.8)[..., None]
            v.rgb_bgr[:] = np.clip(v.rgb_bgr * (1 - a) + rng.normal(tone, 6, v.rgb_bgr.shape[:2])[..., None] * a, 0, 255).astype(np.uint8)


def paint_arm(views: dict[str, CameraView], arm: np.ndarray, rng: np.random.Generator, spread_m: float = 0.0025) -> None:
    """把整条手臂画进照片：颜色和深度都画，边缘往外胖几个像素，像真的深度相机那样。arm: 手臂表面的点（木板坐标系）。"""
    for v in views.values():
        c = (arm - v.T_left_cam[:3, 3]) @ v.T_left_cam[:3, :3]
        c = c[c[:, 2] > 0.08]
        c = c[np.argsort(-c[:, 2])]
        uv, H, W = np.column_stack([c[:, 0] / c[:, 2] * v.fx + v.cx, c[:, 1] / c[:, 2] * v.fy + v.cy]), *v.depth_m.shape
        front = np.full((H, W), 9.0, np.float32)
        for (x, y), z in zip(uv, c[:, 2]):
            if -60 < x < W + 60 and -60 < y < H + 60:
                cv2.circle(front, (int(round(x)), int(round(y))), int(np.ceil(v.fx * spread_m / z)), float(z), -1)
        front = cv2.morphologyEx(front, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))          # 补上点和点之间的缝，外轮廓不变胖
        scene = np.where(np.isfinite(v.depth_m), v.depth_m, 9.0)
        near = _nearer(front, int(rng.integers(1, 5)), int(rng.integers(1, 5)))
        hit, fat = front < scene - 0.004, near < scene - 0.004
        v.depth_m[fat] = near[fat] + rng.normal(0, 0.002, int(fat.sum())).astype(np.float32)
        v.depth_m[hit & (rng.random((H, W)) < 0.02)] = np.nan
        a = cv2.GaussianBlur(hit.astype(np.float32), (0, 0), 0.8)[..., None]
        v.rgb_bgr[:] = np.clip(v.rgb_bgr * (1 - a) + (60.0 + 90.0 * (front[..., None] % 0.05) / 0.05) * a, 0, 255).astype(np.uint8)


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

    def __init__(self, parts: list[trimesh.Trimesh], T_obj: np.ndarray) -> None:
        self.m = _model(parts, object_mass(parts), True)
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
        touching = lambda: any((c.geom1 in self.finger and c.geom2 in self.objg) or (c.geom2 in self.finger and c.geom1 in self.objg) for c in (d.contact[k] for k in range(d.ncon)))  # noqa: E731
        touch, up = touching(), T6[:3, 3] + np.array([0, 0, 0.10])
        if touch:                # 没夹到东西就不用再抬
            step(450, T6[:3, 3], up, -0.004, -0.004)
            if d.xpos[self.obj][2] - z0 > 0.05:
                step(150, up, up, -0.004, -0.004)
            touch = touching()
        rise = float(d.xpos[self.obj][2] - z0)
        return {"ok": bool(rise > 0.05 and touch and held >= MIN_HELD_M), "rise_mm": rise * 1000, "held_mm": held * 1000, "press_n": press, "pushed_mm": pushed * 1000}


# ---------------------------------------------------------------- 闭环仿真
def measure_basket(cfg: BenchConfig, base_views: dict[str, CameraView]) -> BasketAnalysis:
    """背景照片里那个竹篮的篮口和提手（left_base）。"""
    pts = np.vstack([v.unproject(z_min=0.14, z_max=1.5, in_left_base=True)[0] for v in base_views.values()])
    return analyze_basket(cfg, apply(cfg.T_left_board, pts))


def _basket_geoms(cfg: BenchConfig, b: BasketAnalysis, n: int = 28) -> str:
    """竹篮的碰撞形状：一圈直壁加拱形提手（木板坐标系）。篮底就是桌面。"""
    hit, out = 'contype="1" conaffinity="3"', ""
    at = lambda xy, z: apply(cfg.T_board_left, np.array([[*xy, z]]))[0]        # noqa: E731
    for a in np.arange(n) * 2.0 * np.pi / n:
        x, y, h = at(b.center_xy_m + (b.radius_m + 0.005) * np.array([np.cos(a), np.sin(a)]), b.rim_z_m)
        out += f'<geom type="box" size="0.004 {np.pi * b.radius_m / n * 1.1:.4f} {(h + TABLE_M) / 2:.4f}" pos="{x:.4f} {y:.4f} {(h - TABLE_M) / 2:.4f}" euler="0 0 {a:.4f}" {hit}/>'
    if len(b.handle_points_left) >= 20:
        top = b.handle_points_left[b.handle_points_left[:, 2] > b.handle_max_z_m - 0.06, :2]
        along = np.linalg.svd(top - top.mean(0), full_matrices=False)[2][0]
        mid = top.mean(0) + along * float((b.center_xy_m - top.mean(0)) @ along)
        half = float(np.sqrt(max(1e-4, b.radius_m**2 - np.sum((mid - b.center_xy_m) ** 2))))
        arch = [at(mid + along * half * np.cos(t), b.rim_z_m + (b.handle_max_z_m - 0.008 - b.rim_z_m) * np.sin(t)) for t in np.linspace(0.0, np.pi, 15)]
        for p, q in zip(arch[:-1], arch[1:]):
            out += f'<geom type="capsule" size="0.008" fromto="{" ".join(f"{v:.4f}" for v in (*p, *q))}" {hit}/>'
    return out


class World:
    """木板上的几个物体和一只夹爪，一直存在：抓、搬、松手都真的发生，被碰歪的物体下一次就从歪的位置开始。"""

    def __init__(self, cfg: BenchConfig, items: list[tuple[list[trimesh.Trimesh], np.ndarray]], *, mu: float = MU_FINGER, grip_n: float = GRIP_N, density: float = 1.0,
                 basket: BasketAnalysis | None = None) -> None:
        self.cfg, self.parts, self.basket, n = cfg, [p for p, _ in items], basket, len(items)
        meshes, hand, drive = _hand(mu, grip_n)
        assets, bodies = dict(_gripper()[0]), ""
        for j, parts in enumerate(self.parts):
            assets.update({f"o{j}_{i}.stl": _stl(p) for i, p in enumerate(parts)})
            meshes += "".join(f'<mesh name="o{j}_{i}" file="o{j}_{i}.stl"/>' for i in range(len(parts)))
            bodies += f'<body name="obj{j}" pos="{j} 3 1"><freejoint name="oj{j}"/>{_object_geoms(f"o{j}_", parts, object_mass(parts) * density, mu)}</body>'
        self.m = m = mujoco.MjModel.from_xml_string(f'''<mujoco>{OPTIONS}<asset>{meshes}</asset><worldbody>
        {_board_geoms(cfg)}{bodies}{_basket_geoms(cfg, basket) if basket is not None else ""}
        <body name="hand" pos="0 0 1" gravcomp="1"><freejoint name="hj"/>{hand}</body></worldbody>{drive}
        <size memory="120M"/></mujoco>''', assets)
        self.d = d = mujoco.MjData(m)
        self.adr = [int(m.joint(f"oj{j}").qposadr[0]) for j in range(n)]
        self.dof = [int(m.joint(f"oj{j}").dofadr[0]) for j in range(n)]
        self.h, self.hv, self.f = int(m.joint("hj").qposadr[0]), int(m.joint("hj").dofadr[0]), int(m.joint("jl").qposadr[0])
        self.hand = m.body("hand").id
        fingers = {m.body("fl").id, m.body("fr").id}
        self.finger_geom = np.isin(m.geom_bodyid, list(fingers))
        self.owner = np.full(m.ngeom, -1)
        for j in range(n):
            self.owner[m.geom_bodyid == m.body(f"obj{j}").id] = j
        self.where = ["board"] * n        # board | basket | lost
        for j, (_, T) in enumerate(items):
            d.qpos[self.adr[j] : self.adr[j] + 3], d.qpos[self.adr[j] + 3 : self.adr[j] + 7] = T[:3, 3], _quat(T[:3, :3])
        d.qpos[self.f : self.f + 2] = d.ctrl[0] = 0.0475
        mujoco.mj_forward(m, d)

    def lie_down(self, seconds: float = 1.0) -> None:
        """手离得远远的，让堆着的东西按这里的摩擦力自己放稳。"""
        for _ in range(int(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def pose(self, j: int) -> np.ndarray:
        T, b = np.eye(4), self.m.body(f"obj{j}").id
        T[:3, :3], T[:3, 3] = self.d.xmat[b].reshape(3, 3), self.d.xpos[b]
        return T

    def shove(self, xy: np.ndarray, rng: np.random.Generator) -> bool:
        """有人把离 xy 最近的那个东西贴着板面挪开 3~9 厘米、转个方向，不压到别的东西。没地方放就不挪，返回挪了没有。"""
        there = [j for j, w in enumerate(self.where) if w == "board"]
        size, mid = {}, {}
        for j in there:
            v, T = np.concatenate([p.vertices for p in self.parts[j]]), self.pose(j)
            c = v.mean(0)
            size[j], mid[j] = float(np.linalg.norm((v - c) @ T[:3, :3].T[:, :2], axis=1).max()), (T[:3, :3] @ c + T[:3, 3])[:2]
        j = min(there, key=lambda i: float(np.linalg.norm(mid[i] - xy)), default=None)
        if j is None:
            return False
        for _ in range(60):
            far, way, turn = rng.uniform(0.03, 0.09), rng.uniform(0, 2 * np.pi), rng.uniform(-np.pi, np.pi)
            to = mid[j] + far * np.array([np.cos(way), np.sin(way)])
            clear = all(np.linalg.norm(to - mid[i]) > size[i] + size[j] + 0.005 for i in there if i != j)
            if not clear or not on_board(self.cfg, np.append(to, 0.02)):
                continue
            T, R = self.pose(j), np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
            pivot = np.append(mid[j], 0.0)
            p, q = R @ (T[:3, 3] - pivot) + np.append(to, 0.0), _quat(R @ T[:3, :3])
            self.d.qpos[self.adr[j] : self.adr[j] + 3], self.d.qpos[self.adr[j] + 3 : self.adr[j] + 7] = p, q
            self.d.qvel[self.dof[j] : self.dof[j] + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
            return True
        return False

    def on_board(self) -> list[tuple[list[trimesh.Trimesh], np.ndarray]]:
        return [(self.parts[j], self.pose(j)) for j, w in enumerate(self.where) if w == "board"]

    def touching(self) -> set[int]:
        """正被手指碰着的物体。"""
        c = self.d.contact
        g = np.asarray(c.geom).reshape(-1, 2)[: self.d.ncon]
        hit = np.concatenate([g[self.finger_geom[g[:, 0]], 1], g[self.finger_geom[g[:, 1]], 0]]) if len(g) else np.zeros(0, int)
        return {int(j) for j in self.owner[hit] if j >= 0}

    def make_room(self, T: np.ndarray, rng: np.random.Generator) -> None:
        """手要从 T 开始：随机摆的东西要是正好在手里，物理一算就会被弹飞，先挪到木板上别的地方。"""
        hand = (self.owner < 0) & (self.m.geom_bodyid > 0)              # 木板、桌面、竹篮都是 0 号
        for _ in range(30):
            self.place_hand(T)
            g = np.asarray(self.d.contact.geom).reshape(-1, 2)[: self.d.ncon]
            inside = [j for a, b in g for h, j in ((a, self.owner[b]), (b, self.owner[a])) if hand[h] and j >= 0]
            if not inside:
                return
            v, P = np.concatenate([p.vertices for p in self.parts[inside[0]]]).mean(0), self.pose(inside[0])
            self.shove((P[:3, :3] @ v + P[:3, 3])[:2], rng)
        raise RuntimeError("木板上找不到地方，手里的东西挪不开")

    def place_hand(self, T: np.ndarray) -> None:
        d = self.d
        d.qpos[self.h : self.h + 3], d.qpos[self.h + 3 : self.h + 7] = T[:3, 3], _quat(T[:3, :3])
        d.qvel[self.hv : self.hv + 6] = 0.0
        mujoco.mj_forward(self.m, d)

    def advance(self, T0: np.ndarray, T1: np.ndarray, seconds: float) -> None:
        """手从 T0 匀速走到 T1（差别很小，位置线性插值）。手臂的柔度：平移约 4 N/mm、最大 60 N，转动约 80 N·m/rad。"""
        m, d = self.m, self.d
        n = max(1, int(round(seconds / m.opt.timestep)))
        q1, vel, dq = _quat(T1[:3, :3]), (T1[:3, 3] - T0[:3, 3]) / (n * m.opt.timestep), np.zeros(3)
        for i in range(n):
            a = (i + 1) / n
            f = 4000.0 * ((1 - a) * T0[:3, 3] + a * T1[:3, 3] - d.qpos[self.h : self.h + 3]) - 110.0 * (d.qvel[self.hv : self.hv + 3] - vel)
            d.xfrc_applied[self.hand, :3] = f * min(1.0, 60.0 / max(float(np.linalg.norm(f)), 1e-9))
            mujoco.mju_subQuat(dq, q1, d.qpos[self.h + 3 : self.h + 7])
            d.xfrc_applied[self.hand, 3:] = d.xmat[self.hand].reshape(3, 3) @ np.clip(80.0 * dq - 1.2 * d.qvel[self.hv + 3 : self.hv + 6], -6.0, 6.0)
            mujoco.mj_step(m, d)

    def sort_out(self) -> None:
        """物体停下后看它在哪：竹篮口里、木板上，还是掉到外面了。进了竹篮或掉在外面的都移走。"""
        for j, w in enumerate(self.where):
            if w != "board":
                continue
            centre = np.concatenate([p.vertices for p in self.parts[j]]).mean(0)
            xy = (self.pose(j) @ np.append(centre, 1.0))[:3]
            left = apply(self.cfg.T_left_board, xy[None])[0]
            if on_board(self.cfg, xy) and xy[2] > 0.0:
                continue
            self.where[j] = "basket" if self.basket is not None and np.linalg.norm(left[:2] - self.basket.center_xy_m) < self.basket.radius_m else "lost"
            self.d.qpos[self.adr[j] : self.adr[j] + 3] = [2.0 + j * 0.5, 3.0, 0.3]
            self.d.qvel[self.dof[j] : self.dof[j] + 6] = 0.0


class Trial:
    """在木板上的一堆东西里真抓一次，每次都从同一个场面开始：直线伸下去 → 合爪 → 抬起 → 像搬去竹篮那样绕着底座甩过去，快慢和真机 100% 时差不多。"""

    DOWN_S, WAIT_S, SHUT_MPS, GRIP_S, LIFT_S, SWING_S, TICK_S = 0.60, 0.06, 0.14, 0.25, 0.75, 1.10, 0.02

    def __init__(self, cfg: BenchConfig, items: list[tuple[list[trimesh.Trimesh], np.ndarray]]) -> None:
        self.w = w = World(cfg, items)
        self.cfg, m, d = cfg, w.m, w.d
        w.lie_down()
        self.start = d.qpos.copy()
        self.bodies = [m.body(f"obj{j}").id for j in range(len(items))]
        self._mass, self._inertia = m.body_mass.copy(), m.body_inertia.copy()
        self.rough = np.flatnonzero(w.finger_geom | (w.owner >= 0))
        self.high = [float((np.concatenate([p.vertices for p in w.parts[j]]) @ T[:3, :3].T + T[:3, 3])[:, 2].max()) for j, T in enumerate(self.poses())]

    def poses(self) -> list[np.ndarray]:
        return [self.w.pose(j) for j in range(len(self.bodies))]

    def reset(self, rng: np.random.Generator) -> None:
        """回到开始的场面；摩擦、重量、夹持力重新随机：真机上这些都不确定。"""
        m, d = self.w.m, self.w.d
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.start
        m.geom_friction[self.rough, 0] = rng.uniform(0.35, 0.65)
        k = rng.uniform(0.6, 1.8, len(self.bodies))
        m.body_mass[self.bodies], m.body_inertia[self.bodies] = self._mass[self.bodies] * k, self._inertia[self.bodies] * k[:, None]
        f = rng.uniform(4.0, 9.0)
        m.actuator_forcerange[0] = [-2 * f, 2 * f]

    def run(self, T6: np.ndarray, opening: float, rng: np.random.Generator, err: np.ndarray, aim: int) -> dict:
        """T6: 抓取时 link6 的位姿（木板坐标系）。err: 见 random_error。aim: 本来想抓第几个物体。"""
        self.reset(rng)
        w, d, n = self.w, self.w.d, len(self.bodies)
        turn = lambda a: np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])          # noqa: E731
        T6, tip = T6.copy(), T6[:3, 3] + TIP_Z_M * T6[:3, 2] + err[:3]
        T6[:3, :3] = turn(err[3]) @ T6[:3, :3]
        T6[:3, 3] = tip - TIP_Z_M * T6[:3, 2]
        base = self.cfg.T_board_left[:3, 3]
        smooth = lambda t: float(np.clip(t, 0.0, 1.0)) ** 2 * (3.0 - 2.0 * float(np.clip(t, 0.0, 1.0)))         # noqa: E731
        others = max([self.high[j] for j in range(n) if j != aim], default=0.0)
        rise = float(np.clip(others - tip[2] + 0.09, 0.12, 0.24))               # 旁边有更高的东西就抬得更高再转，和真的规划一样
        lift_s = self.LIFT_S * (rise / 0.12) ** 0.7
        swing, lean = rng.uniform(np.radians(-80), np.radians(-40)), rng.uniform(0.0, np.radians(25)) * rng.choice([-1, 1])
        axis = turn(rng.uniform(0, np.pi)) @ np.array([1.0, 0.0, 0.0])
        end = lift_s - 0.30 + self.SWING_S

        def away(t: float) -> np.ndarray:
            """合爪以后 t 秒，手该在哪。"""
            s = smooth((t - lift_s + 0.30) / self.SWING_S)
            R = turn(swing * s) @ trimesh.transformations.rotation_matrix(lean * s, axis)[:3, :3]
            at = turn(swing * s) @ (tip + [0.0, 0.0, rise * smooth(t / lift_s)] - base) + base
            T = np.eye(4)
            T[:3, :3] = R @ T6[:3, :3]
            T[:3, 3] = at - TIP_Z_M * T[:3, 2]
            return T

        def back(m: float) -> np.ndarray:
            T = T6.copy()
            T[:3, 3] -= m * T6[:3, 2]
            return T

        d.qpos[w.f : w.f + 2] = d.ctrl[0] = opening / 2.0
        w.place_hand(back(0.08))
        first = d.xpos[self.bodies].copy()
        steps = round(self.DOWN_S / self.TICK_S)
        for i in range(steps):
            w.advance(back(0.08 * (1.0 - smooth(i / steps))), back(0.08 * (1.0 - smooth((i + 1) / steps))), self.TICK_S)
        w.advance(T6, T6, self.WAIT_S)
        down = d.xpos[self.bodies].copy()
        shut = opening
        while shut > -0.008:
            shut = max(-0.008, shut - self.SHUT_MPS * self.TICK_S)
            d.ctrl[0] = shut / 2.0
            w.advance(T6, T6, self.TICK_S)
        w.advance(T6, T6, self.GRIP_S)
        held, closed = float(d.qpos[w.f] + d.qpos[w.f + 1]), d.xpos[self.bodies].copy()
        got, up, t = w.touching(), None, 0.0
        while t < (end if got else 0.30) - 1e-6:               # 没夹到东西：只再等一会儿，看有没有东西滚下去
            w.advance(away(t) if got else T6, away(t + self.TICK_S) if got else T6, self.TICK_S)
            t += self.TICK_S
            if up is None and got and t >= lift_s - 0.30:
                up = w.touching()
        w.advance(away(end) if got else T6, away(end) if got else T6, 0.20)
        last, now = d.xpos[self.bodies].copy(), w.touching() if got else set()
        inhand = np.array([j in now and last[j, 2] > first[j, 2] + 0.05 for j in range(n)])
        far = np.where(inhand, 0.0, np.linalg.norm(last - first, axis=1))
        off = np.array([not inhand[j] and not (on_board(self.cfg, last[j]) and last[j, 2] > 0.0) for j in range(n)])
        return {"held_mm": held * 1000, "inhand": inhand, "moved": far, "off": off, "gripped": np.array([j in got for j in range(n)]), "lifted": np.array([up is not None and j in up for j in range(n)]),
                "pushed": np.linalg.norm(down - first, axis=1), "shut": np.linalg.norm(closed - down, axis=1)}


class SimArm(Moves):
    """和 SafeLeftArm 接口一样的假手臂，夹爪在 World 里动。err: 整个场景固定的标定误差（木板坐标系 4x4）。

    手臂跟随指令有滞后，手指有最快速度；clock 是仿真里一共过了多少秒。手附近没有物体、手里也没有东西时不跑物理。
    """

    # 从真机的录像数据里量的：关节落后指令 0.10~0.15 秒，手指约 0.1 秒后开始动，每秒 120~150 mm
    DELAY_S, LAG_S, FINGER_DELAY_S, FINGER_MPS = 0.06, 0.06, 0.08, 0.14

    def __init__(self, cfg: BenchConfig, kin: PiperKinematics, world: World, err: np.ndarray, reading_offset_m: float = 0.0) -> None:
        super().__init__()
        self.cfg, self.kin, self.world, self.err, self.offset = cfg, kin, world, err, reading_offset_m
        self.q = self.q_seen = cfg.left_arm.park.copy()
        self.clock, self.active, self._alone_s, self._drive, self.stop_event = 0.0, False, 0.0, 0.095, None
        self._sent = [self.q.copy()] * (round(self.DELAY_S * HZ) + 1)                       # 已经发出、手臂还没照做的指令
        self._sent_grip = [self._grip_target_m] * (round(self.FINGER_DELAY_S * HZ) + 1)
        self._size = []
        for parts in world.parts:
            v = np.concatenate([p.vertices for p in parts])
            self._size.append((v.mean(0), float(np.linalg.norm(v - v.mean(0), axis=1).max())))

    def __enter__(self) -> "SimArm":
        return self

    def __exit__(self, *_) -> None:
        pass

    def _check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            self.hold_here()
            raise OperatorStopped(STOPPED)

    def _pose(self, q: np.ndarray) -> np.ndarray:
        return self.err @ self.cfg.T_board_left @ self.kin.fk_link6(q)

    def read(self) -> tuple[np.ndarray, float]:
        f = self.world.f
        return self.q_seen.copy(), float(self.world.d.qpos[f] + self.world.d.qpos[f + 1]) - self.offset

    def _near(self, T: np.ndarray) -> bool:
        """手离木板上的东西近不近，要不要跑物理。"""
        tip = T[:3, 3] + TIP_Z_M * T[:3, 2]
        for j, where in enumerate(self.world.where):
            if where == "board":
                P, (c, r) = self.world.pose(j), self._size[j]
                at = P[:3, :3] @ c + P[:3, 3]
                if np.linalg.norm((tip - at)[:2]) < r + 0.10 and tip[2] < at[2] + r + 0.05:
                    return True
        return False

    def _tick(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        w, dt = self.world, 1.0 / HZ
        self._last_cmd = np.array(q, dtype=np.float64)
        self._sent, self._sent_grip = [*self._sent[1:], self._last_cmd], [*self._sent_grip[1:], self._grip_target_m]
        before, self.q = self.q, self.q + (self._sent[0] - self.q) * (1.0 - np.exp(-dt / self.LAG_S))
        self._drive += float(np.clip(self._sent_grip[0] + self.offset - self._drive, -self.FINGER_MPS * dt, self.FINGER_MPS * dt))
        self.clock += dt
        T0, T1 = self._pose(before), self._pose(self.q)
        close = self._near(T1)
        if close and not self.active:
            self.active = True
            w.place_hand(T0)
        self.q_seen = self.q
        if self.active:
            w.d.ctrl[0] = self._drive / 2.0
            w.advance(T0, T1, dt)
            hand = w.d.qpos[w.h : w.h + 3]
            if np.linalg.norm(hand - T1[:3, 3]) > 0.0015:           # 手被顶住了，关节读数看得出来
                T = T1.copy()
                T[:3, 3] = hand
                self.q_seen = self.kin.nudge(self.q, np.linalg.inv(self.err @ self.cfg.T_board_left) @ T)
            self._alone_s = 0.0 if close or w.touching() else self._alone_s + dt
            if self._alone_s > 0.6:
                w.sort_out()
                self.active = False
        else:
            w.d.qpos[w.f : w.f + 2] = self._drive / 2.0
        return self.read()

    def hold_here(self) -> None:
        """手指顶在东西上时卸掉压力：停在手现在的位置。"""
        self.q = self.q_seen.copy()
        self._last_cmd = self.q.copy()
        self._sent = [self.q.copy()] * len(self._sent)

    def now(self) -> float:
        return self.clock

    def calm(self) -> None:
        """全部停下来，等东西落稳，再看每个物体在哪。"""
        self.rest(0.7)
        self.world.sort_out()
