"""收集"抓取特征 → 物理仿真成败"的数据，用来定打分公式。用法同 bench_grasp.py。"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import bench_grasp as B  # noqa: E402
import simkit as K  # noqa: E402

from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.cameras import load_snapshot  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.kinematics import PiperKinematics  # noqa: E402
from anygrasp_real.sampler import GraspSampler, ObjectSolid  # noqa: E402


def main() -> None:
    part, n = (int(v) for v in sys.argv[1].split("/"))
    reps = int(sys.argv[2])
    first = int(os.environ.get("FIRST_REP", "10"))
    cfg = load_bench_config()
    bz = float(cfg.board["surface_z_m"])
    kin = PiperKinematics(cfg.left_arm)
    chk = CollisionChecker(cfg, kin)
    base = load_snapshot(cfg, B.LIVE / "runs/web_20261223_025257/snapshot")
    bg = K.build_background(cfg, B.LIVE / "runs")
    far = cfg.left_arm.park.copy()
    if part % 2 == 0:                        # 一半场景手臂停在画面里，一半已让开
        bg = K.without_arm(cfg, bg, base)
        far[0] = np.radians(100.0)
    gs = GraspSampler(cfg, kin)
    begin, budget = time.time(), float(os.environ.get("BENCH_SECONDS", "55"))
    out = open(sys.argv[3], "w", encoding="utf-8")
    # 与评测用不同的摆放（rep 从 10 开始），避免在评测题上调参
    jobs = [(nm, r) for nm in B.NAMES for r in range(first, first + reps)]
    jobs = [jobs[i] for i in np.random.default_rng(11).permutation(len(jobs))][part::n]
    for nm, rep in jobs:
        if time.time() - begin > budget:
            break
        rng = np.random.default_rng([rep, B.NAMES.index(nm)])
        parts = K.load_parts(nm, rep)
        T = K.settle(parts, rng, rng.uniform([0.24, -0.05], [0.36, 0.06]), bz, rep % 2 == 1) if parts else None
        if T is None:
            continue
        views, masks = K.render_views(cfg, bg, [(parts, T)], base, rng)
        P.sam_board_masks = lambda *a, m=masks, **k: [x for x in m if x.sum() >= 50]
        try:
            sc = P.perceive_scene(cfg, views, chk, far, 0.095)
        except P.SensingError:
            continue
        if sc.selected is None:
            continue
        judge = K.Judge(parts, T, bz)
        o = sc.selected
        for src, pts in (("seen", o.surface_left if o.surface_left is not None else o.points_left), ("gt", K.true_top_points(parts, T))):
            so = ObjectSolid(pts, bz, o.hidden_left, sc.space) if src == "seen" else ObjectSolid(pts, bz)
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
