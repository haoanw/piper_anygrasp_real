"""给 Contact-GraspNet 微调准备数据：让它在仿真场景里提抓法，每个都在物理仿真里真抓一次，记下成败。

用法：python tools/graspnet_data.py <第几份>/<共几份> <输出 pkl> [秒数] [批次号]     CKPT=权重文件 时用微调过的模型
每个场景、每台相机记一条：网络的输入点云、2048 个点的特征、它提的抓法里试过的那些和成败，还有几何方法找到的成功抓法（教方向用）。
主干网络不动时，输出头直接用这里存下的特征训练，不需要显卡（见 finetune_graspnet.py）。只用训练用的物体。
"""

import os
import pickle
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import compare_graspers as C  # noqa: E402

FROM_NET, FROM_GEO = 20, 40        # 每个场景试抓多少个：GraspNet 提的（两台相机平分）、几何方法提的
FLIP = np.diag([-1.0, -1.0, 1.0])  # 网络内部的相机坐标：x 左、y 上、z 前


def region(cgn, views, name, obj, scene_pts):
    """和 ContactGraspNetEstimator.propose 一样裁剪点云。返回 (2048 点的网络输入, 中心, 相机→left_base)。"""
    from data import preprocess_pc_for_inference

    T_lc = views[name].T_left_cam
    T_cl = np.linalg.inv(T_lc)
    cam = lambda p: (p @ T_cl[:3, :3].T + T_cl[:3, 3]).astype(np.float32)          # noqa: E731
    boxes, _ = cgn.estimator.extract_3d_cam_boxes(cam(scene_pts), {1: cam(obj.points_left)})
    if 1 not in boxes:
        return None
    pc, mean = preprocess_pc_for_inference(boxes[1].squeeze(), 2048, return_mean=True, convert_to_internal_coords=True)
    return pc.astype(np.float32), mean.reshape(3), T_lc


def forward(model, pc):
    """返回 (每个点的 128 维特征, 预测)。"""
    import torch

    keep = {}
    hook = model.fp1.register_forward_hook(lambda m, i, o: keep.update(f=o))
    with torch.inference_mode():
        out = model(torch.from_numpy(pc[None]))
    hook.remove()
    return keep["f"][0].T.numpy(), {k: v[0].numpy() for k, v in out.items() if k in ("pred_grasps_cam", "pred_scores", "pred_points")}


def main() -> None:
    import contextlib
    import io

    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    part, n = (int(v) for v in sys.argv[1].split("/"))
    budget, batch = float(sys.argv[3]) if len(sys.argv) > 3 else 55.0, int(sys.argv[4]) if len(sys.argv) > 4 else 0
    K, cfg, kin, chk, base, bg = C.setup()
    from anygrasp_real import sampler as S
    from anygrasp_real.config import apply
    from anygrasp_real.grasp import ContactGraspNetEstimator, side_input

    gs = S.GraspSampler(cfg, kin)
    cgn = ContactGraspNetEstimator(weights=Path(os.environ["CKPT"]) if os.environ.get("CKPT") else None, forward_passes=1)
    model = cgn.estimator.model
    rows, begin = [], time.time()
    for k in range(part, 100000, n):
        if time.time() - begin > budget:
            break
        rng = np.random.default_rng([700 + batch, k])
        got = C.look(K, cfg, chk, base, bg, rng, exam=False)
        if got is None:
            continue
        name, parts, T, sc, views, _ = got
        o = sc.selected
        solid = S.ObjectSolid(o.surface if o.surface is not None and len(o.surface) >= 30 else o.points, hidden=o.hidden, space=sc.space)
        clear, judge = gs.clearance(solid.top), K.Judge(parts, T)

        def attempt(R, tip, opening, rng=rng, judge=judge):
            judge.randomize(rng)
            T6 = np.eye(4)
            T6[:3, :3], T6[:3, 3] = R, tip - 0.143 * R[:, 2]
            return judge.run(T6, opening, err=np.append(rng.normal(0, [0.0030, 0.0030, 0.0015]), rng.normal(0, np.radians(2.0))))["ok"]

        # 几何方法的抓法：成功的拿来教方向和宽度
        R, tip = gs.sample(solid)
        good = []
        if len(R):
            ev = solid.evaluate(R, tip)
            ok = np.flatnonzero(ev.ok)
            if len(ok):
                w = 0.1 + ev.score[ok]
                for i in rng.choice(ok, min(FROM_GEO, len(ok)), replace=False, p=w / w.sum()):
                    if attempt(R[i], ev.tip[i], float(ev.opening[i])):
                        good.append(np.r_[R[i].ravel(), ev.tip[i], ev.width[i]])
        out = {"name": name, "batch": batch, "k": k, "good": np.array(good, np.float32).reshape(-1, 13), "views": []}
        lo, hi = o.low - [0.028, 0.028, 0.015], o.high + [0.028, 0.028, 0.025]
        for cam in views:
            with contextlib.redirect_stdout(io.StringIO()):
                got = region(cgn, views, cam, o, sc.scene_points_left)
            if got is None:
                continue
            pc, mean, T_lc = got
            centre = np.linalg.inv(T_lc) @ np.r_[(o.bbox_min_left + o.bbox_max_left) / 2.0, 1.0]
            cgn.side = torch.tensor(side_input(centre[:3], cam)[None])
            feat, pred = forward(model, pc)
            G = pred["pred_grasps_cam"].copy()
            G[:, :3, 3] += mean
            Tb = cfg.T_board_left @ T_lc @ np.block([[FLIP, np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])      # 网络坐标 → 木板坐标
            G = np.einsum("ij,njk->nik", Tb, G)
            pts, p = apply(Tb, pred["pred_points"] + mean), pred["pred_scores"].ravel()
            # link6 坐标：Y=开合轴，Z=接近轴；GraspNet 的 x 是开合轴
            Rg = np.stack([np.cross(G[:, :3, 0], G[:, :3, 2]), G[:, :3, 0], G[:, :3, 2]], axis=2)
            tg = G[:, :3, 3] + (0.1034 + 0.015) * G[:, :3, 2]
            width = 2.0 * np.linalg.norm(G[:, :3, 3] + 0.1034 * G[:, :3, 2] - pts, axis=1)
            on = np.all((pts > lo) & (pts < hi) & (pts[:, 2:] > 0.004), axis=1) & (Rg[:, 2, 2] < 0.15)
            low = tg[:, 2] - 0.011 * np.abs(Rg[:, 2, 0])
            tg = tg - (np.maximum(0.0, clear - low) / np.maximum(-Rg[:, 2, 2], 0.3))[:, None] * Rg[:, :, 2]
            idx = np.flatnonzero(on)
            tried = []
            if len(idx):
                w = 0.03 + p[idx]
                for i in rng.choice(idx, min(len(idx), 60), replace=False, p=w / w.sum()):
                    if len(tried) >= FROM_NET // 2:
                        break
                    if not gs.reach(Rg[i][None], tg[i][None]).any():
                        tried.append((i, -1.0))                  # 手臂够不着，也算不能用
                        continue
                    tried.append((i, float(attempt(Rg[i], tg[i], float(min(width[i] + 0.030, 0.095))))))
            out["views"].append({
                "cam": cam, "pc": pc.astype(np.float16), "mean": mean, "T_board_net": Tb.astype(np.float32), "side": cgn.side[0].numpy(), "feat": feat.astype(np.float16), "points": pred["pred_points"].astype(np.float16),
                "on": on, "score": p.astype(np.float16), "tried": np.array(tried, np.float32).reshape(-1, 2),
            })
        rows.append(out)
    with open(sys.argv[2], "wb") as f:
        pickle.dump(rows, f)
    t = [v["tried"] for r in rows for v in r["views"]]
    t = np.concatenate(t) if t else np.zeros((0, 2))
    print(f"{part}: {len(rows)} 个场景，GraspNet 的抓法试了 {len(t)} 个，够不着 {np.mean(t[:, 1] < 0) * 100:.0f}%，够得着的里面成功 {np.mean(t[t[:, 1] >= 0, 1]) * 100:.0f}%", flush=True)


if __name__ == "__main__":
    main()
