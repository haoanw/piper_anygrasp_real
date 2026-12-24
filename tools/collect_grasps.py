"""收集"抓取 → 物理仿真成败"的数据，用来训练打分模型（见 train_quality.py）。

用法：python tools/collect_grasps.py <第几份>/<共几份> <输出 pkl> [秒数] [批次号]（EXAM=1 时只用留作考试的物体）
每个物体：按真实相机的模糊和噪声渲染 → 感知 → 生成候选 → 挑二十来个候选（一半是网络最看好的），各加一次随机误差真做一遍。
同一批次号的物体摆放完全可复现；训练和评测用不同的批次号。
"""

import dataclasses
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import simkit as K  # noqa: E402

from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.kinematics import PiperKinematics  # noqa: E402
from anygrasp_real.sampler import Evaluated, GraspSampler, ObjectSolid, grasp_net  # noqa: E402

PER_OBJECT = 24


def main() -> None:
    part, n = (int(v) for v in sys.argv[1].split("/"))
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 55.0
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    cfg = load_bench_config()
    kin = PiperKinematics(cfg.left_arm)
    chk = CollisionChecker(cfg, kin)
    base = K.load_board_views(cfg, K.LIVE / K.BASE_PHOTO)
    bg = K.without_arm(cfg, K.build_background(cfg), base)
    look = cfg.left_arm.look
    gs = GraspSampler(cfg, kin)
    if grasp_net() is not None:
        grasp_net().nets = grasp_net().nets[:1]        # 采集数据只用一个网络，快三倍
    begin, rows = time.time(), []
    for k in range(part, 100000, n):
        if time.time() - begin > budget:
            break
        rng = np.random.default_rng([batch, k])
        name, parts = K.random_object(rng, exam=os.environ.get("EXAM") == "1")
        T = K.settle(parts, rng, K.random_spot(rng), bool(rng.random() < 0.5)) if parts else None
        if T is None:
            continue
        views, masks = K.render_views(cfg, bg, [(parts, T)], base, rng)
        masks = K.jitter_masks(masks, rng)
        P.sam_board_masks = lambda *a, m=masks, **k: [x for x in m if x.sum() >= 50]
        try:
            sc = P.perceive_scene(cfg, {a: dataclasses.replace(v, T_left_cam=cfg.T_left_board @ v.T_left_cam) for a, v in views.items()}, chk, look, 0.095)
        except P.SensingError:
            continue
        if sc.selected is None:
            continue
        o = sc.selected
        pts = o.surface if o.surface is not None and len(o.surface) >= 30 else o.points
        so = ObjectSolid(pts, hidden=o.hidden, space=sc.space)
        R, tip = gs.sample(so)
        if not len(R):
            continue
        ev = so.evaluate(R, tip)
        ok = np.flatnonzero(ev.ok & gs.reach(R, ev.tip).any(1))
        if not len(ok):
            continue
        # 一半是打分网络最看好的（它看走眼的往往就是这些），其余按公式分数加权随机挑，好坏都要有
        Rk, top, _ = gs.rank(so, R, tip, 3 * PER_OBJECT)
        lead = rng.permutation(len(Rk))[: PER_OBJECT // 4]
        lead = np.unique(np.r_[np.arange(min(PER_OBJECT // 4, len(Rk))), lead])
        w = 0.15 + ev.score[ok]
        pick = rng.choice(ok, size=min(PER_OBJECT - len(lead), len(ok)), replace=False, p=w / w.sum())
        Rs = np.concatenate([Rk[lead], R[pick]])
        ev = Evaluated(*(np.concatenate([getattr(top, f.name)[lead], getattr(ev, f.name)[pick]]) for f in dataclasses.fields(Evaluated)))
        judge = K.Judge(parts, T)
        res = []
        for i in range(len(Rs)):
            T6 = np.eye(4)
            T6[:3, :3], T6[:3, 3] = Rs[i], ev.tip[i] - 0.143 * Rs[i][:, 2]
            err = np.append(rng.normal(0, [0.0030, 0.0030, 0.0015]), rng.normal(0, np.radians(2.0)))
            judge.randomize(rng)
            r = judge.run(T6, float(ev.opening[i]), err=err)
            res.append([r["ok"], r["rise_mm"], r["held_mm"], r["pushed_mm"], r["press_n"]])
        S = K.true_top_points(parts, T)
        rows.append({
            "obj": name, "batch": batch, "k": k, "mass": K.object_mass(parts), "pieces": len(sc.objects), "cut": K.is_cut(masks[0]),
            "surface": pts.astype(np.float32), "hidden": None if o.hidden is None else np.asarray(o.hidden, np.float32),
            "truth": np.asarray(S, np.float32)[:: max(1, len(S) // 4000)],
            "R": Rs.astype(np.float32), "tip": ev.tip.astype(np.float32), "opening": ev.opening.astype(np.float32), "width": ev.width.astype(np.float32),
            "feat": ev.feat.astype(np.float32), "score": ev.score.astype(np.float32), "result": np.array(res, np.float32), "lead": len(lead),
        })
    with open(sys.argv[2], "wb") as f:
        pickle.dump(rows, f)
    print(part, len(rows), sum(len(r["result"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
