"""同一批没见过的物体上，比较几种"选抓法"的办法，每种办法选出来的抓法都在物理仿真里加随机误差抓几次。

用法：python tools/compare_graspers.py run <第几份>/<共几份> <输出 jsonl> [秒数]     每个物体写一行；CKPT=权重文件 时用微调过的 GraspNet，CGN=0 时跳过它（快很多）
      python tools/compare_graspers.py report <jsonl ...>
只用 CPU。物体来自 simkit.web_names() 里留作考试的那些，训练时从没用过。
"""

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

TRIALS = 6
POOL = 10          # 估计上限时，每个物体多试几个不同的抓法
NAMES = {
    "geo_formula": "几何候选 + 旧公式", "geo_net": "几何候选 + 打分网络", "cgn": "GraspNet 自己选", "cgn_net": "GraspNet 候选 + 打分网络",
    "both_net": "两种候选 + 打分网络", "best": "上限：候选里实际最好的",
}


def setup():
    import simkit as K

    from anygrasp_real.collision import CollisionChecker
    from anygrasp_real.config import load_bench_config
    from anygrasp_real.kinematics import PiperKinematics

    cfg = load_bench_config()
    kin = PiperKinematics(cfg.left_arm)
    base = K.load_board_views(cfg, K.LIVE / K.BASE_PHOTO)
    return K, cfg, kin, CollisionChecker(cfg, kin), base, K.without_arm(cfg, K.build_background(cfg), base)


def look(K, cfg, chk, base, bg, rng, exam=True):
    """随机放一个物体、拍照、识别。返回 (名字, 零件, 位姿, 场景, 相机画面)；看不见或放不稳返回 None。"""
    from anygrasp_real import perception as P

    name, parts = K.random_object(rng, exam=exam)
    T = K.settle(parts, rng, rng.uniform([0.22, -0.06], [0.37, 0.07]), bool(rng.random() < 0.5)) if parts else None
    if T is None:
        return None
    views, masks = K.render_views(cfg, bg, [(parts, T)], base, rng)
    masks = K.jitter_masks(masks, rng)
    P.sam_board_masks = lambda *a, m=masks, **k: [x for x in m if x.sum() >= 50]
    views = {a: dataclasses.replace(v, T_left_cam=cfg.T_left_board @ v.T_left_cam) for a, v in views.items()}
    try:
        sc = P.perceive_scene(cfg, views, chk, cfg.left_arm.look, 0.095)
    except P.SensingError:
        return None
    return None if sc.selected is None else (name, parts, T, sc, views)


def run(part: int, n: int, out: str, budget: float) -> None:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    K, cfg, kin, chk, base, bg = setup()
    from anygrasp_real import sampler as S
    from anygrasp_real.config import apply
    from anygrasp_real.grasp import ContactGraspNetEstimator

    gs, net = S.GraspSampler(cfg, kin), S.grasp_net
    cgn = ContactGraspNetEstimator(weights=Path(os.environ["CKPT"]) if os.environ.get("CKPT") else None)
    A = cfg.T_board_left
    begin = time.time()
    seed = int(os.environ.get("SEED", "1"))
    with open(out, "a", encoding="utf-8") as f:
        for k in range(part, 100000, n):
            if time.time() - begin > budget:
                break
            rng = np.random.default_rng([500 + seed, k])
            got = look(K, cfg, chk, base, bg, rng)
            if got is None:
                continue
            name, parts, T, sc, views = got
            o = sc.selected
            pts = o.surface if o.surface is not None and len(o.surface) >= 30 else o.points
            solid = S.ObjectSolid(pts, hidden=o.hidden, space=sc.space)
            R, tip = gs.sample(solid)
            t0 = time.time()
            raw = [] if os.environ.get("CGN") == "0" else cgn.propose(cfg, views, o, sc.scene_points_left)
            t_cgn = time.time() - t0
            Rg = np.array([A[:3, :3] @ np.column_stack([np.cross(g.closing, g.approach), g.closing, g.approach]) for g in raw]).reshape(-1, 3, 3)
            tg = apply(A, np.array([g.tip_left for g in raw])) if raw else np.zeros((0, 3))
            reach = np.array([gs._reachable(r, t) for r, t in zip(Rg, tg)], dtype=bool)       # 手臂够不着的不算
            choice: dict[str, tuple] = {}

            def first(key, R, tip):          # 用打分网络或公式排序后的第一个
                if len(R):
                    Rk, ev, p = gs.rank(solid, R, tip, POOL)
                    if len(Rk):
                        choice[key] = (Rk[0], ev.tip[0], float(ev.opening[0]), float(p[0]))
                        return [(Rk[i], ev.tip[i], float(ev.opening[i])) for i in range(len(Rk))]
                return []

            S.grasp_net = lambda: None
            first("geo_formula", R, tip)
            S.grasp_net = net
            pool = first("geo_net", R, tip)
            pool_g = first("cgn_net", Rg[reach], tg[reach])
            first("both_net", np.concatenate([R, Rg[reach]]), np.concatenate([tip, tg[reach]]))
            clear = gs.clearance(solid.top)
            for g, Ri, ti in zip(raw, Rg, tg):    # GraspNet 自己的排序：第一个手臂够得着的；手指会碰板就沿来路抬高一点
                low = ti[2] - 0.011 * abs(Ri[2, 0])
                ti = ti - max(0.0, clear - low) / max(-Ri[2, 2], 0.3) * Ri[:, 2]
                if gs._reachable(Ri, ti):
                    choice["cgn"] = (Ri, ti, min(g.width_m + 0.030, 0.095), g.score)
                    break
            judge = K.Judge(parts, T)

            def attempt(R_, tip_, opening, i):
                r = np.random.default_rng([seed, k, i])       # 各种办法用同样的随机误差、摩擦和重量
                judge.randomize(r)
                T6 = np.eye(4)
                T6[:3, :3], T6[:3, 3] = R_, tip_ - 0.143 * R_[:, 2]
                return judge.run(T6, opening, err=np.append(r.normal(0, [0.0030, 0.0030, 0.0015]), r.normal(0, np.radians(2.0))))["ok"]

            row = {"k": k, "seed": seed, "name": name, "size": np.round((o.high - o.low) * 1000).tolist(), "n_geo": len(R), "n_cgn": len(raw), "n_reach": int(reach.sum()), "t_cgn": round(t_cgn, 1)}
            done: dict[bytes, float] = {}
            for key, (R_, tip_, op, p) in choice.items():
                tag = np.round(np.r_[R_.ravel(), tip_, op], 4).tobytes()
                if tag not in done:
                    done[tag] = float(np.mean([attempt(R_, tip_, op, i) for i in range(TRIALS)]))
                row[key], row[key + "_p"] = done[tag], round(p, 3)
            # 上限：两边各拿几个不同的抓法，用一半试验挑最好的，另一半试验算成绩，避免把运气当本事
            both = [*pool[: POOL // 2 if pool_g else POOL], *pool_g[: POOL // 2], *([choice["cgn"][:3]] if "cgn" in choice else [])]
            if both:
                res = np.array([[attempt(*g, 100 + i) for i in range(TRIALS)] for g in both], dtype=float)
                h = TRIALS // 2
                row["best"] = float((res[np.argmax(res[:, :h].mean(1)), h:].mean() + res[np.argmax(res[:, h:].mean(1)), :h].mean()) / 2)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def report(paths: list[str]) -> None:
    rows = [json.loads(x) for p in paths for x in open(p, encoding="utf-8")]
    if not rows:
        return print("还没有结果")
    print(f"{len(rows)} 个没见过的物体（{len({r['name'] for r in rows})} 种），每个抓法抓 {TRIALS} 次；GraspNet 平均给 {np.mean([r['n_cgn'] for r in rows]):.0f} 个候选（手臂够得着的 {np.mean([r['n_reach'] for r in rows]):.0f} 个），{np.mean([r['n_cgn'] == 0 for r in rows]) * 100:.0f}% 的物体一个都没有，每次 {np.mean([r['t_cgn'] for r in rows]):.0f} 秒")
    ref = np.array([r.get("geo_net", 0.0) for r in rows])
    for key, label in NAMES.items():
        if not any(key in r for r in rows):
            continue
        v = np.array([r.get(key, 0.0) for r in rows])
        d = v - ref
        print(f"{label:24s} 成功率 {v.mean() * 100:5.1f} ± {100 * v.std() / len(v) ** 0.5:.1f}%   没有可用抓法 {np.mean([key not in r for r in rows]) * 100:4.1f}%   和「几何候选 + 打分网络」相差 {d.mean() * 100:+5.1f} ± {100 * d.std() / len(d) ** 0.5:.1f}")
    b = np.array([r.get("best", 0.0) for r in rows])
    print(f"连最好的抓法也抓不起来（上限 < 0.2）的物体 {np.mean(b < 0.2) * 100:.0f}%：", sorted({r["name"].removeprefix("gso/") for r, x in zip(rows, b) if x < 0.2})[:12])


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2:])
    else:
        run(*(int(v) for v in sys.argv[2].split("/")), sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 55.0)
