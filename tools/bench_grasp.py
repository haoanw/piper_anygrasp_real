"""抓取生成器的离线基准：随机物体放到真实背景里，比较不同方法给出的抓取在物理仿真里能不能抓起来。

用法：python tools/bench_grasp.py <第几份>/<共几份> [每个物体的摆放次数] [输出 jsonl]
每做完一个场景就写一行；超过 BENCH_SECONDS（默认 55 秒）停止，已完成的结果不丢。
"""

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
from anygrasp_real.cameras import load_snapshot  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.grasp import GeometricGraspEstimator  # noqa: E402
from anygrasp_real.kinematics import PiperKinematics  # noqa: E402
from anygrasp_real.planner import grasp_to_link6  # noqa: E402
from anygrasp_real.sampler import GraspSampler, ObjectSolid  # noqa: E402

LIVE = Path("/home/phl/workspace/piper_anygrasp_real")
NAMES = """001_bottle 002_bowl 004_fluted-block 005_french-fries 006_hamburg 018_microphone 019_coaster 020_hammer 021_cup 023_tissue-box 024_scanner 030_drill
032_screwdriver 033_fork 035_apple 039_mug 041_shoe 043_book 045_sand-clock 046_alarm-clock 047_mouse 048_stapler 049_shampoo 050_bell 052_dumbbell 055_small-speaker 057_toycar
058_markpen 059_pencup 068_boxdrink 070_paymentsign 071_can 072_electronicscale 073_rubikscube 074_displaystand 075_bread 077_phone 078_phonestand 079_remotecontrol 080_pillbottle
081_playingcards 082_smallshovel 085_gong 086_woodenblock 092_notebook 093_brush-pen 094_rest 095_glue 099_fan 100_seal 101_milk-tea 105_sauce-can 107_soap 109_hydrating-oil
111_callbell 112_tea-box 113_coffee-box 114_bottle 115_perfume 116_keyboard 117_whiteboard-eraser 118_tooth-paste 119_mini-chalkboard 120_plant""".split()


def main() -> None:
    part, n = (int(v) for v in sys.argv[1].split("/"))
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    cfg = load_bench_config()
    bz = float(cfg.board["surface_z_m"])
    kin = PiperKinematics(cfg.left_arm)
    chk = CollisionChecker(cfg, kin)
    bg = K.build_background(cfg, LIVE / "runs")
    base = load_snapshot(cfg, LIVE / "runs/web_20261223_025257/snapshot")
    q_arm = cfg.left_arm.park.copy()
    if os.environ.get("ARM") == "clear":        # 拍照前手臂先让开
        bg = K.without_arm(cfg, bg, base)
        q_arm[0] = np.radians(100.0)
    gs = GraspSampler(cfg, kin)
    begin, budget = time.time(), float(os.environ.get("BENCH_SECONDS", "55"))
    out = open(sys.argv[3] if len(sys.argv) > 3 else f"/tmp/pag_bench_{part}.jsonl", "w", encoding="utf-8")

    def emit(row: dict) -> None:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()

    # 固定种子打乱顺序：没跑完时，已完成的部分仍是有代表性的抽样
    jobs = [(nm, r) for nm in NAMES for r in range(reps)]
    jobs = [jobs[i] for i in np.random.default_rng(7).permutation(len(jobs))][part::n]
    for j, (nm, rep) in enumerate(jobs):
        if time.time() - begin > budget:
            emit({"unfinished": len(jobs) - j})
            break
        clock = [time.time()]
        rng = np.random.default_rng([rep, NAMES.index(nm)])
        parts = K.load_parts(nm, rep)
        if parts is None:
            continue
        # 奇数次放倒：同一物体换一种姿态
        T = K.settle(parts, rng, rng.uniform([0.27, -0.02], [0.34, 0.05]), bz, rep % 2 == 1)
        if T is None:
            continue
        w = np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T + T[:3, 3]
        size = (w.max(0) - w.min(0)) * 1000
        if max(size[0], size[1]) > 215:
            continue
        clock.append(time.time())
        views, masks = K.render_views(cfg, bg, [(parts, T)], base, rng)
        P.sam_board_masks = lambda *a, m=masks, **k: [x for x in m if x.sum() >= 50]
        clock.append(time.time())
        try:
            sc = P.perceive_scene(cfg, views, chk, q_arm, 0.095)
        except P.SensingError as e:
            emit({"obj": nm, "rep": rep, "size": size.round().tolist(), "seen": False, "why": str(e)})
            continue
        row = {"obj": nm, "rep": rep, "size": size.round().tolist(), "seen": sc.selected is not None, "why": "; ".join(o.reason for o in sc.skipped)}
        clock.append(time.time())
        if sc.selected is None:
            emit(row)
            continue
        o = sc.selected
        judge = K.Judge(parts, T, bz)
        errs = [None] + [np.append(rng.normal(0, [0.003, 0.003, 0.0015]), rng.normal(0, np.radians(2))) for _ in range(2)]
        truth = K.true_top_points(parts, T)
        seen = o.surface_left if o.surface_left is not None else o.points_left
        a, b = ObjectSolid(seen, bz, o.hidden_left), ObjectSolid(truth, bz)
        row["err"] = [round(float(v) * 1000, 1) for v in (*(a.com[:2] - b.com[:2]), a.top - b.top, *((np.ptp(a.V, axis=0) - np.ptp(b.V, axis=0))[:2]))]
        row["hidden"] = round(float((masks[0] & sc.robot_mask_high).sum() / max(1, masks[0].sum())), 2)
        for tag, pts in (("new", seen), ("gt", truth)):
            t0 = time.time()
            so = ObjectSolid(pts, bz, o.hidden_left, sc.space) if tag == "new" else ObjectSolid(pts, bz)
            R, tip = gs.sample(so)
            Rk, ev, rob = gs.rank(so, R, tip, 40)
            row[tag + "_s"] = round(time.time() - t0, 2)
            res = []
            for i in range(min(3 if tag == "new" else 1, len(rob))):
                T6 = np.eye(4)
                T6[:3, :3], T6[:3, 3] = Rk[i], ev.tip[i] - 0.143 * Rk[i][:, 2]
                rr = [judge.run(T6, float(ev.opening[i]), err=e) for e in (errs if i == 0 else errs[:1])]
                res.append({"q": round(float(rob[i]), 2), "w": round(float(ev.width[i]) * 1000), "ok": [r["ok"] for r in rr], "held": round(rr[0]["held_mm"]), "press": round(max(r["press_n"] for r in rr)),
                            "push": round(rr[0]["pushed_mm"]), "tilt": round(float(np.degrees(np.arccos(-Rk[i][2, 2])))), "ang": round(float(ev.angle_deg[i]))})
            row[tag] = res
        geo = GeometricGraspEstimator().propose(cfg, o)
        for c in geo:
            T6 = grasp_to_link6(c, bz)
            if T6 is not None:
                op = float(np.clip(max(c.width_m + 0.038, 0.088), 0.055, 0.095))
                rr = [judge.run(T6, op, err=e) for e in errs]
                row["geo"] = [{"w": round(c.width_m * 1000), "ok": [r["ok"] for r in rr], "press": round(max(r["press_n"] for r in rr))}]
                break
        clock.append(time.time())
        row["clock"] = [round(b - a, 2) for a, b in zip(clock[:-1], clock[1:])]   # 放稳、渲染、感知、抓取+判定
        emit(row)
    out.close()


if __name__ == "__main__":
    main()
