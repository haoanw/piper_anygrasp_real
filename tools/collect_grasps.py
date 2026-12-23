"""收集"抓取特征 → 物理仿真成败"的数据，用来定打分公式（grasp_quality.json）。

用法：python tools/collect_grasps.py <第几份>/<共几份> <每个物体摆几次> <输出 jsonl>；超过 BENCH_SECONDS（默认 55 秒）停止。
"""

import dataclasses
import json
import os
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
from anygrasp_real.sampler import GraspSampler, ObjectSolid  # noqa: E402


def main() -> None:
    part, n = (int(v) for v in sys.argv[1].split("/"))
    reps = int(sys.argv[2])
    first = int(os.environ.get("FIRST_REP", "10"))
    cfg = load_bench_config()
    kin = PiperKinematics(cfg.left_arm)
    chk = CollisionChecker(cfg, kin)
    base = K.load_board_views(cfg, K.LIVE / K.BASE_PHOTO)
    bg = K.build_background(cfg)
    far = cfg.left_arm.park.copy()
    if part % 2 == 0:                        # 一半场景手臂停在画面里，一半已让开
        bg = K.without_arm(cfg, bg, base)
        far[0] = np.radians(100.0)
    gs = GraspSampler(cfg, kin)
    begin, budget = time.time(), float(os.environ.get("BENCH_SECONDS", "55"))
    out = open(sys.argv[3], "w", encoding="utf-8")
    # 与评测用不同的摆放（rep 从 10 开始），避免在评测题上调参
    jobs = [(nm, r) for nm in K.NAMES for r in range(first, first + reps)]
    jobs = [jobs[i] for i in np.random.default_rng(11).permutation(len(jobs))][part::n]
    for nm, rep in jobs:
        if time.time() - begin > budget:
            break
        rng = np.random.default_rng([rep, K.NAMES.index(nm)])
        parts = K.load_parts(nm, rep)
        T = K.settle(parts, rng, rng.uniform([0.24, -0.05], [0.36, 0.06]), rep % 2 == 1) if parts else None
        if T is None:
            continue
        views, masks = K.render_views(cfg, bg, [(parts, T)], base, rng)
        P.sam_board_masks = lambda *a, m=masks, **k: [x for x in m if x.sum() >= 50]
        try:
            sc = P.perceive_scene(cfg, {n: dataclasses.replace(v, T_left_cam=cfg.T_left_board @ v.T_left_cam) for n, v in views.items()}, chk, far, 0.095)
        except P.SensingError:
            continue
        if sc.selected is None:
            continue
        judge = K.Judge(parts, T)
        o = sc.selected
        for src, pts in (("seen", o.surface if o.surface is not None else o.points), ("gt", K.true_top_points(parts, T))):
            so = ObjectSolid(pts, hidden=o.hidden, space=sc.space) if src == "seen" else ObjectSolid(pts)
            R, tip = gs.sample(so)
            if not len(R):
                continue
            ev = so.evaluate(R, tip)
            ok = np.flatnonzero(ev.ok)
            if not len(ok):
                continue
            w = 0.15 + ev.score[ok]
            pick = rng.choice(ok, size=min(22, len(ok)), replace=False, p=w / w.sum())
            for i in pick:
                T6 = np.eye(4)
                T6[:3, :3], T6[:3, 3] = R[i], ev.tip[i] - 0.143 * R[i][:, 2]
                e = np.append(rng.normal(0, [0.0035, 0.0035, 0.0015]), rng.normal(0, np.radians(2.5)))
                judge.randomize(rng)
                r = judge.run(T6, float(ev.opening[i]), err=e)
                out.write(json.dumps({"obj": nm, "rep": rep, "src": src, "ok": r["ok"], "held": round(r["held_mm"], 1), "push": round(r["pushed_mm"], 1), "f": [round(float(v), 2) for v in ev.feat[i]], "q": round(float(ev.score[i]), 3)}) + "\n")
        out.flush()
    out.close()


if __name__ == "__main__":
    main()
