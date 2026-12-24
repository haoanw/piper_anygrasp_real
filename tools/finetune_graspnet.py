"""用物理仿真的成败微调 Contact-GraspNet，让它学会我们的夹爪、相机和手臂够得着的方向。

用法：python tools/finetune_graspnet.py <输出 pt> <graspnet_data.py 生成的 pkl ...>
默认只调四个输出头（用存好的特征，CPU 几分钟）；FULL=1 连主干一起调（要显卡，约 5 GB 显存）。CKPT=上一轮的权重 时接着调。
三个目标：1) 方向和宽度：贴着成功抓法接触点的那些点，学最接近的那个成功抓法；2) 置信度：它自己提的抓法真抓成了没有，够不着也算失败；
3) 位置：输出头多看"这块点云在相机里的位置"，因为相机固定，等于告诉它物体离手臂多远。
注意：Contact-GraspNet 的许可证只允许非商用，微调出来的权重也一样。
"""

import os
import pickle
import sys
import time
from pathlib import Path

FULL = os.environ.get("FULL") == "1"
if not FULL:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from anygrasp_real.grasp import ContactGraspNetEstimator  # noqa: E402

NEAR_M, K_POS = 0.010, 8


def targets(row: dict, v: dict) -> dict[str, np.ndarray]:
    """每个点该学的方向和宽度（网络坐标系，最多 K_POS 个备选）：从这一点按那个成功抓法的方向和宽度去抓，指尖正好落在它的位置。"""
    n = len(v["points"])
    b, a, w, m = np.zeros((n, K_POS, 3), np.float32), np.zeros((n, K_POS, 3), np.float32), np.zeros((n, K_POS), np.float32), np.zeros((n, K_POS), bool)
    good = row["good"].astype(np.float64)
    if len(good):
        Tb = v["T_board_net"].astype(np.float64)
        p = (v["points"].astype(np.float64) + v["mean"]) @ Tb[:3, :3].T + Tb[:3, 3]
        R, tip, width = good[:, :9].reshape(-1, 3, 3), np.tile(good[:, 9:12], (2, 1)), np.tile(good[:, 12], 2)
        app, base = np.tile(R[:, :, 2], (2, 1)), np.concatenate([R[:, :, 1], -R[:, :, 1]])       # base: 从接触点指向对侧，两侧都行
        at = p[:, None] + width[:, None] / 2 * base + 0.015 * app
        low = at[..., 2] - np.tile(0.011 * np.abs(R[:, 2, 0]), 2)
        at = at - (np.maximum(0.0, row["clear"] - low) / np.maximum(-app[:, 2], 0.3))[..., None] * app        # 会碰板的沿来路抬高，和使用时一样
        d = np.linalg.norm(at - tip, axis=2)
        o = np.argsort(d, axis=1)[:, :K_POS]
        k = o.shape[1]
        m[:, :k] = np.take_along_axis(d, o, axis=1) < NEAR_M
        b[:, :k], a[:, :k], w[:, :k] = (base @ Tb[:3, :3])[o], (app @ Tb[:3, :3])[o], width[o]
    y = np.full(n, -1.0, np.float32)           # -1 = 没试过
    t = v["tried"]
    y[t[:, 0].astype(int)] = np.maximum(t[:, 1], 0.0)
    return {"b": b, "a": a, "w": w, "m": m, "y": y}


def loss_fn(net, x, t, bins, bin_weights):
    """x: 每个点的特征 (B, 128, N)。返回 (方向, 宽度, 置信度) 三项损失。"""
    b = F.normalize(net.grasp_dir_head(x), dim=1)
    a = net.grasp_approach_head(x)
    a = F.normalize(a - (a * b).sum(1, keepdim=True) * b, dim=1)
    off, conf = net.grasp_offset_head(x), net.binary_seg_head(x)[:, 0]
    err = (1 - torch.einsum("bcn,bnkc->bnk", b, t["b"])) + (1 - torch.einsum("bcn,bnkc->bnk", a, t["a"]))
    err = torch.where(t["m"], err, torch.full_like(err, 1e3))
    e, k = err.min(2)
    has = t["m"].any(2)
    n = has.sum().clamp(min=1)
    w = torch.gather(t["w"], 2, k[..., None])[..., 0]
    label = F.one_hot(torch.clamp(torch.bucketize(w, bins) - 1, 0, 9), 10).float()
    width = (F.binary_cross_entropy_with_logits(off.transpose(1, 2), label, reduction="none") * bin_weights).mean(2)
    tested = t["y"] >= 0
    seg = F.binary_cross_entropy_with_logits(conf[tested], t["y"][tested]) if tested.any() else conf.sum() * 0
    return (e * has).sum() / n, (width * has).sum() / n, seg


def main() -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.manual_seed(0)
    rows = [r for p in sys.argv[2:] for r in pickle.load(open(p, "rb"))]
    names = sorted({r["name"] for r in rows})
    held = set(np.random.default_rng(0).permutation(names)[: max(1, len(names) // 10)])
    est = ContactGraspNetEstimator(weights=Path(os.environ["CKPT"]) if os.environ.get("CKPT") else None)
    net = est.estimator.model
    if not est.wide:
        est.widen_heads(net)
    dev = next(net.parameters()).device
    cfgd = est.estimator._contact_grasp_cfg["DATA"]["labels"]
    bins, bw = torch.tensor(cfgd["offset_bins"], dtype=torch.float32, device=dev), torch.tensor(cfgd["bin_weights"], dtype=torch.float32, device=dev)
    data = {True: [], False: []}
    for r in rows:
        for v in r["views"]:
            t = targets(r, v)
            if t["m"].any() or (t["y"] >= 0).any():
                data[r["name"] in held].append({**t, "f": v["feat"].astype(np.float32).T, "pc": v["pc"].astype(np.float32), "points": v["points"].astype(np.float32), "side": v["side"]})
    sets = {k: {q: torch.tensor(np.stack([d[q] for d in v])) for q in v[0]} for k, v in data.items() if v}
    print(f"训练 {len(data[False])} 张、留出 {len(data[True])} 张；有成功抓法可学的点 {sets[False]['m'].any(2).float().mean() * 100:.0f}%，试过的抓法 {int((sets[False]['y'] >= 0).sum())} 个，成功 {sets[False]['y'][sets[False]['y'] >= 0].mean() * 100:.0f}%", flush=True)
    heads = [net.grasp_dir_head, net.grasp_approach_head, net.grasp_offset_head, net.binary_seg_head]
    if FULL:
        opt = torch.optim.AdamW([{"params": [p for h in heads for p in h.parameters()], "lr": 5e-4}, {"params": [p for n_, p in net.named_parameters() if "head" not in n_], "lr": 5e-5}], weight_decay=1e-2)
        epochs, B = int(os.environ.get("EPOCHS", "15")), 4
    else:
        opt = torch.optim.AdamW([p for h in heads for p in h.parameters()], lr=1e-3, weight_decay=1e-2)
        epochs, B = int(os.environ.get("EPOCHS", "30")), 16
    n = len(data[False])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups], total_steps=epochs * max(1, n // B))

    def step(s, idx):
        d = {k: x[idx].to(dev) for k, x in s.items()}
        est.side = d["side"]
        if FULL:                 # 主干每次会打乱点的顺序，按坐标找回来
            keep = {}
            hook = net.fp1.register_forward_hook(lambda m, i, o: keep.update(p=i[0], f=o))
            net(d["pc"])
            hook.remove()
            j = torch.cdist(keep["p"].transpose(1, 2).float(), d["points"]).argmin(2)
            d["f"] = keep["f"]
            for q in ("b", "a", "w", "m", "y"):
                d[q] = torch.stack([d[q][i][j[i]] for i in range(len(j))])
        return loss_fn(net, d["f"], d, bins, bw)

    def evaluate():
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(data[True]), B):
                out.append([float(x) for x in step(sets[True], torch.arange(i, min(i + B, len(data[True]))))])
        return np.mean(out, axis=0).round(3).tolist()

    t0 = time.time()
    print(f"调之前，留出物体上的损失（方向 / 宽度 / 置信度）{evaluate()}", flush=True)
    for e in range(epochs):
        net.eval() if not FULL else net.train()
        for h in heads:
            h.train()
        order = torch.randperm(n)
        for i in range(max(1, n // B)):
            ld, lw, ls = step(sets[False], order[i * B : (i + 1) * B])
            opt.zero_grad()
            (ld + lw + ls).backward()
            opt.step()
            sched.step()
        if e % 5 == 4 or e == epochs - 1:
            print(f"第 {e + 1:2d} 轮 {evaluate()}  {time.time() - t0:.0f}s", flush=True)
    net.eval()
    torch.save({"model": net.state_dict(), "wide_heads": True}, sys.argv[1])


if __name__ == "__main__":
    main()
