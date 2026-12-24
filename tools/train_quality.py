"""训练抓取打分网络：看两指之间和周围的局部外形，预测这一抓在物理仿真里成功的概率。

数据由 collect_grasps.py 生成。只用 CPU，不占显卡。
  python tools/train_quality.py prep <pkl ...>     算好网络的输入，存到 runs/grasps/set/
  python tools/train_quality.py cv <0~4> [百分比]  交叉验证：按物体种类分五份，在没见过的物体上考；五份可以同时跑。
                                                   给了百分比就只用这么多种物体训练，用来看物体种类变多有没有用
  python tools/train_quality.py report [百分比]    五份都跑完后汇总
  python tools/train_quality.py curves             重新拟合粗选用的公式 src/anygrasp_real/grasp_quality.json
  python tools/train_quality.py fit <序号>         用全部数据训练一个网络（可以同时训几个）
  python tools/train_quality.py join               把训好的几个网络合成 src/anygrasp_real/grasp_net.npz
"""

import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from anygrasp_real.sampler import FEATURES, ObjectSolid  # noqa: E402

SET = ROOT / "runs/grasps/set"


def _inputs(path: str) -> list[tuple]:
    out = []
    for r in pickle.load(open(path, "rb")):
        so = ObjectSolid(r["surface"].astype(np.float64), hidden=r["hidden"])
        R, tip, opening = r["R"].astype(np.float64), r["tip"].astype(np.float64), r["opening"].astype(np.float64)
        out.append((r["obj"], np.round(so.patch(R, tip) * 127).astype(np.int8), so.context(R, tip, opening), r["feat"], r["score"], r["result"][:, 0] * (r["result"][:, 2] >= 1.5)))       # 第 2 列是夹住时的开度（mm），太小的不算
    return out


def prepare(paths: list[str]) -> None:
    with ProcessPoolExecutor(16) as ex:
        rows = [r for x in ex.map(_inputs, paths) for r in x]
    n = [len(r[5]) for r in rows]
    SET.mkdir(parents=True, exist_ok=True)
    np.save(SET / "patch.npy", np.concatenate([r[1] for r in rows]))
    np.savez(
        SET / "rest.npz", context=np.concatenate([r[2] for r in rows]), feat=np.concatenate([r[3] for r in rows]).astype(np.float32), old=np.concatenate([r[4] for r in rows]),
        y=np.concatenate([r[5] for r in rows]).astype(np.float32), group=np.repeat(np.arange(len(rows)), n), name=np.repeat(np.array([r[0] for r in rows]), n),
    )
    print(f"{len(rows)} 个物体，{sum(n)} 次抓取")


def load() -> dict[str, np.ndarray]:
    z = np.load(SET / "rest.npz")
    return {**{k: z[k] for k in z.files}, "patch": np.load(SET / "patch.npy", mmap_mode="r")}


def training_set(d: dict) -> np.ndarray:
    """训练用哪些数据。HOLD_OUT="名字 名字 ..." 时留出这些物体不训练，用来在闭环仿真里考没见过的物体。"""
    return np.flatnonzero(~np.isin(d["name"], os.environ.get("HOLD_OUT", "").split()))


def folds(d: dict) -> np.ndarray:
    names = np.unique(d["name"])
    of = dict(zip(np.random.default_rng(0).permutation(names), np.arange(len(names)) % 5))
    return np.array([of[n] for n in d["name"]])


def build(width: int, n_side: int, drop: float):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = width
            self.conv = nn.Sequential(
                nn.Conv2d(14, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
            )
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * w * 4 * 2 + n_side, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, patch, side):
            import torch

            return self.head(torch.cat([self.conv(patch), side], 1))[:, 0]

    return Net()


def train(d: dict, idx: np.ndarray, *, epochs: int = 14, width: int = 24, seed: int = 0):
    """返回 (网络, 归一化参数)。夹爪左右对称，训练时随机镜像。"""
    import torch

    torch.manual_seed(seed)
    f = d["feat"][idx]
    lo, mid, hi = np.quantile(f, [0.02, 0.5, 0.98], axis=0)
    scale = np.maximum((hi - lo) / 2.5, 1e-6)
    side = np.concatenate([d["context"], np.clip((d["feat"] - mid) / scale, -3, 3)], axis=1).astype(np.float32)
    P, S, Y = torch.tensor(np.asarray(d["patch"][idx])), torch.tensor(side[idx]), torch.tensor(d["y"][idx])
    net = build(width, side.shape[1], 0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
    B, n = 512, len(idx)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (n // B))
    for _ in range(epochs):
        net.train()
        order = torch.randperm(n)
        for i in range(n // B):
            b = order[i * B : (i + 1) * B]
            p, s = P[b].float() / 127, S[b].clone()
            fy, fx = torch.rand(B) < 0.5, torch.rand(B) < 0.5
            p = torch.where(fy[:, None, None, None], p.flip(2), p)
            p = torch.where(fx[:, None, None, None], p.reshape(B, 2, 7, 33, 20).flip(2).reshape(B, 14, 33, 20), p)
            s[:, 2] = torch.where(fy, -s[:, 2], s[:, 2])         # context: 1..3 是重心在夹爪里的 x, y, z
            s[:, 1] = torch.where(fx, -s[:, 1], s[:, 1])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(p, s), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net, (mid, scale)


def predict(net, norm, d: dict, idx: np.ndarray) -> np.ndarray:
    import torch

    side = np.concatenate([d["context"], np.clip((d["feat"] - norm[0]) / norm[1], -3, 3)], axis=1).astype(np.float32)
    out = []
    with torch.inference_mode():
        for i in range(0, len(idx), 4096):
            b = idx[i : i + 4096]
            p, s = torch.tensor(np.asarray(d["patch"][b])).float() / 127, torch.tensor(side[b])
            q = s.clone()
            q[:, 2] = -q[:, 2]
            out.append(((net(p, s) + net(p.flip(2), q)) / 2).numpy())
    return np.concatenate(out)


def fit_curves(d: dict, idx: np.ndarray, knots: int = 6, l2: float = 3.0) -> dict:
    """可加逻辑回归：每个特征一条分段线性曲线，相加后过 sigmoid。"""
    X, y = d["feat"][idx].astype(np.float64), d["y"][idx].astype(np.float64)
    kn = [np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, knots))) for j in range(X.shape[1])]
    A = [np.ones(len(X))] + [np.interp(X[:, j], k, np.eye(len(k))[i]) for j, k in enumerate(kn) for i in range(1, len(k))]
    A = np.column_stack(A)
    reg, w = np.eye(A.shape[1]) * l2, np.zeros(A.shape[1])
    reg[0, 0] = 0.0
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-A @ w))
        w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + reg, A.T @ (p - y) + reg @ w)
    out, i = {}, 1
    for name, k in zip(FEATURES, kn):
        if len(k) >= 2:
            out[name] = {"x": k.round(3).tolist(), "y": [0.0, *w[i : i + len(k) - 1].round(4).tolist()]}
        i += len(k) - 1
    return {"about": "粗选抓法用的可加逻辑回归，由 tools/train_quality.py 用 MuJoCo 物理试验拟合", "trials": len(idx), "intercept": round(float(w[0]), 4), "curves": out}


def export(net, norm) -> dict[str, np.ndarray]:
    """换成 grasp_net.py 用的格式：批归一化并进卷积，卷积核排成矩阵。"""
    c, out = net.conv, {}
    for i, (conv, bn) in enumerate(((c[0], c[1]), (c[3], c[4]), (c[7], c[8]), (c[11], c[12]))):
        w, b = conv.weight.detach().numpy(), conv.bias.detach().numpy()
        k = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
        out[f"c{i}w"] = (w * k[:, None, None, None]).transpose(2, 3, 1, 0).reshape(-1, len(k)).astype(np.float32)
        out[f"c{i}b"] = ((b - bn.running_mean.numpy()) * k + bn.bias.detach().numpy()).astype(np.float32)
    for i, layer in enumerate((net.head[1], net.head[4], net.head[6])):
        out[f"f{i}w"], out[f"f{i}b"] = layer.weight.detach().numpy().T.astype(np.float32), layer.bias.detach().numpy().astype(np.float32)
    return {**out, "mid": norm[0].astype(np.float32), "scale": norm[1].astype(np.float32)}


def report(name: str, p: np.ndarray, d: dict) -> None:
    y, g = d["y"], d["group"]
    o = np.argsort(p)
    rank = np.empty(len(p))
    rank[o] = np.arange(len(p))
    n1 = y.sum()
    auc = (rank[y > 0].sum() - n1 * (n1 - 1) / 2) / (n1 * (len(y) - n1))
    edge = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    best = np.array([y[a + np.argmax(p[a:b])] for a, b in zip(edge, np.r_[edge[1:], len(g)])])
    ll = -np.mean(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))
    bins = " ".join(f"{y[(p >= a) & (p < b)].mean() * 100:.0f}" for a, b in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)) if ((p >= a) & (p < b)).sum() > 20)
    print(f"{name:22s} AUC {auc:.3f}  logloss {ll:.3f}  每个物体选最高分的那个，成功 {best.mean() * 100:.1f} ± {100 * best.std() / len(best) ** 0.5:.1f}%  各分数段的真实成功率 {bins}", flush=True)


def main() -> None:
    import torch

    job = sys.argv[1]
    if job == "prep":
        return prepare(sys.argv[2:])
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    d = load()
    part = f"_{sys.argv[-1]}" if job in ("cv", "report") and len(sys.argv) > (3 if job == "cv" else 2) else ""
    if job == "cv":
        k, fold = int(sys.argv[2]), folds(d)
        test, names = np.flatnonzero(fold == k), np.unique(d["name"][fold != k])
        if part:
            names = np.random.default_rng(100 + k).permutation(names)[: max(1, round(len(names) * int(part[1:]) / 100))]
        idx = np.flatnonzero((fold != k) & np.isin(d["name"], names))
        steps = int(os.environ.get("EPOCHS", "14")) * (fold != k).sum()         # 数据少的时候多过几遍，训练步数一样
        net, norm = train(d, idx, epochs=round(steps / len(idx)))
        np.save(SET / f"cv_{k}{part}.npy", predict(net, norm, d, test))
        print(f"第 {k} 份：用 {len(names)} 种物体、{len(idx)} 次抓取训练")
    elif job == "report":
        fold, p = folds(d), np.zeros(len(d["y"]))
        for k in range(5):
            p[fold == k] = np.load(SET / f"cv_{k}{part}.npy")
        print(f"{d['group'].max() + 1} 个物体，{len(p)} 次抓取，成功 {d['y'].mean() * 100:.1f}%")
        report("现在的公式", d["old"].astype(float), d)
        report("看局部外形的网络", 1.0 / (1.0 + np.exp(-p)), d)
    elif job == "curves":
        m = fit_curves(d, training_set(d))
        (ROOT / "src/anygrasp_real/grasp_quality.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"用 {m['trials']} 次抓取拟合了 {len(m['curves'])} 条曲线")
    elif job == "fit":
        k = int(sys.argv[2])
        net, norm = train(d, training_set(d), epochs=int(os.environ.get("EPOCHS", "14")), seed=100 + k)
        np.savez(SET / f"net_{k}.npz", **export(net, norm))
        np.save(SET / f"check_{k}.npy", predict(net, norm, d, np.arange(300)))
    elif job == "join":
        nets = [np.load(p) for p in sorted(SET.glob("net_*.npz"))]
        np.savez_compressed(ROOT / "src/anygrasp_real/grasp_net.npz", count=len(nets), **{f"{i}/{k}": z[k] for i, z in enumerate(nets) for k in z.files})
        from anygrasp_real.grasp_net import GraspNet

        p = GraspNet()(np.asarray(d["patch"][:300]) / np.float32(127), d["context"][:300], d["feat"][:300])
        want = 1.0 / (1.0 + np.exp(-np.mean([np.load(SET / f"check_{i}.npy") for i in range(len(nets))], axis=0)))
        print(f"{len(nets)} 个网络，numpy 和 torch 的结果最多差 {np.abs(p - want).max():.1e}")


if __name__ == "__main__":
    main()
