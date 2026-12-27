"""收集"抓取 → 物理仿真成败"的数据，用来训练打分模型（见 train_quality.py）。

用法：python tools/collect_grasps.py <第几份>/<共几份> <输出 pkl> [秒数] [批次号]（EXAM=1 时只用留作考试的物体，KIND=heap 只要一种场面）
每个场面：单个摆着、紧挨着，或者倒成一堆 → 按真实相机的模糊和噪声渲染 → 感知 → 每个认出来的物体生成候选 → 挑十来个（一半是网络最看好的），
各加一次随机误差真做一遍：伸下去、合爪、抬起、甩向竹篮。记下夹起来没有，别的物体动了没有、有没有掉下木板。
同一批次号的场面完全可复现；训练和评测用不同的批次号。
"""

import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import closed_loop_test as C  # noqa: E402
import simkit as K  # noqa: E402

from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402
from anygrasp_real.config import apply, load_bench_config  # noqa: E402
from anygrasp_real.grasp import neighbours, solid_of  # noqa: E402
from anygrasp_real.kinematics import TIP_Z_M, PiperKinematics  # noqa: E402
from anygrasp_real.sampler import Evaluated, GraspSampler, grasp_net  # noqa: E402

KINDS, SHARE = ("heap", "crowded", "single"), (0.55, 0.2, 0.25)
if os.environ.get("SHAPES") == "sloped":        # 补弱项：一半是斜面形状，再加上靠着木板边、有一截伸出画面的
    KINDS, SHARE = ("heap", "crowded", "single", "rim"), (0.40, 0.15, 0.20, 0.25)
OBJECTS, PER_OBJECT = 4, 12          # 每个场面最多抓几个物体、每个物体试几种抓法


def on_the_rim(cfg, rng: np.random.Generator, pick) -> list[tuple[str, list, np.ndarray]]:
    """一到三件东西，各自放在木板边上，互不碰着。"""
    out, taken, want = [], [], int(rng.integers(1, 4))
    for _ in range(6 * want):
        if len(out) >= want:
            break
        name, parts = pick(rng)
        T = K.settle(parts, rng, np.zeros(2), bool(rng.random() < 0.5)) if parts else None
        if T is None:
            continue
        v = np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T + T[:3, 3]
        by = K.rim_spot(cfg, rng, v)
        if by is None:
            continue
        lo, hi = v[:, :2].min(0) + by - 0.004, v[:, :2].max(0) + by + 0.004
        if any((lo < b).all() and (a < hi).all() for a, b in taken):
            continue
        T[:2, 3] += by
        taken.append((lo, hi))
        out.append((name, parts, T))
    return out


def scene(cfg, rng: np.random.Generator, kind: str) -> list[tuple[str, list, np.ndarray]]:
    pick = lambda r: K.random_object(r, exam=os.environ.get("EXAM") == "1")          # noqa: E731
    if kind == "rim":
        return on_the_rim(cfg, rng, pick)
    if kind != "single":
        return (C.heap if kind == "heap" else C.crowd)(cfg, rng, int(rng.integers(3, 9)), pick=pick)
    name, parts = pick(rng)
    T = K.settle(parts, rng, K.random_spot(rng), bool(rng.random() < 0.5)) if parts else None
    return [] if T is None else [(name, parts, T)]


def misread(masks: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """识别偶尔会出的错：挨着的两个认成一个、一个只认出半边。训练时掺一些，打分网络才知道轮廓里有台阶、缺一块时该怎么抓。"""
    out = [m.copy() for m in masks]
    grow = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0          # noqa: E731
    for i in range(len(out)):
        near = [j for j in range(len(out)) if j != i and out[i].any() and (grow(out[i]) & out[j]).sum() > 25]
        if near and rng.random() < 0.10:
            j = int(rng.choice(near))
            out[i], out[j] = out[i] | out[j], np.zeros_like(out[j])
        elif out[i].sum() > 600 and rng.random() < 0.06:
            v, u = np.nonzero(out[i])
            a = rng.uniform(0, 2 * np.pi)
            t = u * np.cos(a) + v * np.sin(a)
            cut = t > np.percentile(t, rng.uniform(35, 75))
            out[i][v[cut], u[cut]] = False
    return [m for m in out if m.sum() > 40]


def main() -> None:
    part, n = (int(v) for v in sys.argv[1].split("/"))
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 55.0
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    cfg = load_bench_config()
    kin = PiperKinematics(cfg.left_arm)
    chk = CollisionChecker(cfg, kin)
    base = K.load_board_views(cfg, K.LIVE / K.BASE_PHOTO)
    bg = K.without_arm(cfg, K.build_background(cfg), base)
    gs = GraspSampler(cfg, kin)
    if grasp_net() is not None:
        grasp_net().nets = grasp_net().nets[:1]        # 采集数据只用一个网络，快三倍
    begin, rows, tries = time.time(), [], 0
    for k in range(part, 10**6, n):
        if time.time() - begin > budget:
            break
        rng = np.random.default_rng([batch, k])
        kind = os.environ.get("KIND") or str(rng.choice(KINDS, p=SHARE))
        try:
            items = scene(cfg, rng, kind)
            trial = K.Trial(cfg, [(p, T) for _, p, T in items]) if items else None
        except ValueError:                  # 有的扫描模型带着一点点体积都没有的碎片，物理引擎不收
            continue
        if trial is None:
            continue
        poses = trial.poses()
        if not all(K.on_board(cfg, T[:2, 3]) and T[2, 3] > 0.0 for T in poses):          # 放在边上的，没放稳掉下去了
            continue
        views, truth = K.render_views(cfg, bg, [(p, T) for (_, p, _), T in zip(items, poses)], base, rng)
        masks = misread(K.jitter_masks(truth, rng), rng)
        K.use_outlines(masks)
        try:
            sc = P.perceive_scene(cfg, {a: K.dataclasses.replace(v, T_left_cam=cfg.T_left_board @ v.T_left_cam) for a, v in views.items()}, chk, cfg.left_arm.look, 0.095)
        except P.SensingError:
            continue
        for i in rng.permutation(len(sc.objects))[:OBJECTS]:
            o = sc.objects[i]
            share = np.array([float((m & o.mask_high).sum()) / max(1, int(o.mask_high.sum())) for m in truth], np.float32)        # 认出来的这块轮廓，各个物体占多少
            aim = int(np.argmax(share))
            target = P.retarget(cfg, sc, o)
            so = solid_of(cfg, target, o)
            R, tip = gs.sample(so)
            if not len(R):
                continue
            ev, room = gs.feasible(so, R, tip, neighbours(cfg, target, apply(cfg.T_left_board, so.V)))
            ok = np.flatnonzero(ev.ok & ev.camera_ok.any(1))
            if not len(ok):
                continue
            # 一半是打分网络最看好的（它看走眼的往往就是这些），其余按公式分数加权随机挑，好坏都要有
            Rk, top, _ = gs.best(so, R, ev, room, 3 * PER_OBJECT)
            lead = np.unique(np.r_[np.arange(min(PER_OBJECT // 4, len(Rk))), rng.permutation(len(Rk))[: PER_OBJECT // 4]]).astype(int)
            w = 0.15 + ev.score[ok]
            pick = rng.choice(ok, size=min(PER_OBJECT - len(lead), len(ok)), replace=False, p=w / w.sum())
            Rs = np.concatenate([Rk[lead], R[pick]])
            ev = Evaluated(*(np.concatenate([getattr(top, f.name)[lead], getattr(ev, f.name)[pick]]) for f in K.dataclasses.fields(Evaluated)))
            res = []
            for j in range(len(Rs)):
                T6 = np.eye(4)
                T6[:3, :3], T6[:3, 3] = Rs[j], ev.tip[j] - TIP_Z_M * Rs[j][:, 2]
                res.append(trial.run(T6, float(ev.opening[j]), rng, K.random_error(rng), aim))
            tries += len(res)
            f32 = lambda a: np.asarray(a, np.float32)            # noqa: E731
            rows.append({
                "obj": items[aim][0], "batch": batch, "k": k, "kind": kind, "count": len(items), "aim": aim, "share": share, "cut": K.is_cut(truth[aim]), "seen": len(sc.objects),
                "surface": f32(o.surface if o.surface is not None and len(o.surface) >= 30 else o.points), "hidden": None if o.hidden is None else f32(o.hidden), "others": f32(so.around.points),
                "R": f32(Rs), "tip": f32(ev.tip), "opening": f32(ev.opening), "width": f32(ev.width), "feat": f32(ev.feat), "score": f32(ev.score), "lead": len(lead),
                "held": f32([r["held_mm"] for r in res]), **{x: np.array([r[x] for r in res]) for x in ("inhand", "off", "gripped", "lifted")}, **{x: f32([r[x] for r in res]) for x in ("moved", "pushed", "shut")},
            })
    with open(sys.argv[2], "wb") as f:
        pickle.dump(rows, f)
    print(part, len(rows), tries, f"{time.time() - begin:.0f}s", flush=True)


if __name__ == "__main__":
    main()
