"""训练抓取打分网络（src/anygrasp_real/grasp_net.py）：看抓的地方长什么样、旁边有什么，预测这一抓在物理仿真里会怎样：
夹住并搬走、碰动别的物体、有东西掉下木板。

数据由 collect_grasps.py 生成。
  python tools/train_quality.py prep <目录> <pkl ...>     算好网络的输入，存到 <目录>
  python tools/train_quality.py cv <目录> <0~4>           交叉验证：按物体种类分五份，在没见过的物体上考；五份可以同时跑
  python tools/train_quality.py report <目录>             五份都跑完后汇总
  python tools/train_quality.py curves <目录>             重新拟合粗选用的公式 src/anygrasp_real/grasp_quality.json
  python tools/train_quality.py fit <目录> <序号>         用全部数据训练一个网络（可以同时训几个）
  python tools/train_quality.py join <目录>               把训好的几个网络合成 src/anygrasp_real/grasp_net.npz
默认只用 CPU；DEVICE=cuda 时用显卡（约 4 GB，几分钟）。
"""

import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if os.environ.get("DEVICE") != "cuda":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.grasp import RIM_M  # noqa: E402
from anygrasp_real.sampler import FEATURES, Around, ObjectSolid  # noqa: E402

FLIP_X, FLIP_Y = [1, 7, 8], [2, 9]         # 镜像时 context 里要变号的几项
STIR_M = 0.03                              # 别的物体挪了这么远才算碰动
THIN_MM = 1.5                              # 合爪后开度比这还小，真机分不清夹没夹着，不算


def _inputs(path: str) -> list[tuple]:
    cfg, out = load_bench_config(), []
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    board = (x0 - RIM_M, x1 + RIM_M, y0 - RIM_M, y1 + RIM_M)
    for r in pickle.load(open(path, "rb")):
        new = "inhand" in r
        around = Around(r["others"].astype(np.float64), board, cfg.T_board_left[:2, 3]) if new else None
        so = ObjectSolid(r["surface"].astype(np.float64), hidden=r["hidden"], around=around)
        R, tip, opening = r["R"].astype(np.float64), r["tip"].astype(np.float64), r["opening"].astype(np.float64)
        context = so.context(R, tip, opening)
        if new:
            mine = r["share"] > 0.25                     # 认出来的这块轮廓里有谁（认错的时候不止一个）
            mine[r["aim"]] = True
            y = np.column_stack([r["inhand"][:, mine].any(1) & (r["held"] >= THIN_MM), (r["moved"][:, ~mine] > STIR_M).any(1), r["off"].any(1)])
        else:                                            # 早先单个物体、慢慢提起来的数据：没有别的物体，后两项不知道
            context[:, 10] = 1.0
            y = np.column_stack([r["result"][:, 0] * (r["result"][:, 2] >= THIN_MM), np.full(len(R), np.nan), np.full(len(R), np.nan)])
        q8 = lambda a: np.round(a * 127).astype(np.int8)          # noqa: E731
        out.append((r["obj"], q8(so.patch(R, tip)), q8(so.overview(R, tip)), context, r["feat"], r["score"], y.astype(np.float32), {"heap": 2, "crowded": 1, "rim": 3}.get(r.get("kind"), 0) if new else -1, r["batch"] * 10**6 + r["k"] if new else -1))
    return out


def prepare(folder: Path, paths: list[str]) -> None:
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "12"))) as ex:
        rows = [r for x in ex.map(_inputs, paths) for r in x]
    n = [len(r[6]) for r in rows]
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "patch.npy", np.concatenate([r[1] for r in rows]))
    np.save(folder / "view.npy", np.concatenate([r[2] for r in rows]))
    np.savez(
        folder / "rest.npz", context=np.concatenate([r[3] for r in rows]), feat=np.concatenate([r[4] for r in rows]).astype(np.float32), old=np.concatenate([r[5] for r in rows]),
        y=np.concatenate([r[6] for r in rows]), group=np.repeat(np.arange(len(rows)), n), name=np.repeat(np.array([r[0] for r in rows]), n), kind=np.repeat(np.array([r[7] for r in rows]), n), scene=np.repeat(np.array([r[8] for r in rows]), n),
    )
    print(f"{len(rows)} 个物体，{sum(n)} 次抓取，其中 {sum(m for m, r in zip(n, rows) if r[7] >= 0)} 次是新的（像真机那样搬走，旁边有东西）")


def load(folder: Path) -> dict[str, np.ndarray]:
    """EXTRA="目录 目录" 时，把这些整理好的数据也接在后面一起用（分几次采集的）。"""
    if os.environ.get("EXTRA"):
        parts = [_load(Path(f)) for f in [folder, *os.environ["EXTRA"].split()]]
        out = {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in parts[0] if k != "group"}
        return {**out, "group": np.concatenate([p["group"] + 10**7 * i for i, p in enumerate(parts)])}
    return _load(folder)


def _load(folder: Path) -> dict[str, np.ndarray]:
    z = np.load(folder / "rest.npz")
    return {**{k: z[k] for k in z.files}, "patch": np.load(folder / "patch.npy", mmap_mode="r"), "view": np.load(folder / "view.npy", mmap_mode="r")}


def folds(d: dict) -> np.ndarray:
    names = np.unique(d["name"])
    of = dict(zip(np.random.default_rng(0).permutation(names), np.arange(len(names)) % 5))
    return np.array([of[n] for n in d["name"]])


def build(width: int, n_side: int, drop: float):
    import torch
    import torch.nn as nn

    def block(a: int, b: int, pool: bool) -> list:
        return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), *([nn.MaxPool2d(2)] if pool else [])]

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = width
            self.near = nn.Sequential(*block(21, w, False), *block(w, w, True), *block(w, 2 * w, True), *block(2 * w, 2 * w, True), nn.Flatten())
            self.wide = nn.Sequential(*block(4, 16, True), *block(16, 24, True), *block(24, 32, True), nn.Flatten())
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * w * 4 * 2 + 32 * 9 + n_side, 160), nn.ReLU(), nn.Dropout(drop), nn.Linear(160, 64), nn.ReLU(), nn.Linear(64, 3))

        def forward(self, patch, view, side):
            return self.head(torch.cat([self.near(patch), self.wide(view), side], 1))

    return Net()


def _side(d: dict, norm) -> np.ndarray:
    return np.concatenate([d["context"], np.clip((d["feat"] - norm[0]) / norm[1], -3, 3)], axis=1).astype(np.float32)


def train(d: dict, idx: np.ndarray, *, epochs: int = 16, width: int = 24, seed: int = 0):
    """返回 (网络, 归一化参数)。左右镜像都说得通，训练时随机镜像。"""
    import torch

    dev = "cuda" if os.environ.get("DEVICE") == "cuda" else "cpu"
    torch.manual_seed(seed)
    f = d["feat"][idx]
    lo, mid, hi = np.quantile(f, [0.02, 0.5, 0.98], axis=0)
    norm = (mid, np.maximum((hi - lo) / 2.5, 1e-6))
    S, Y = (torch.tensor(np.asarray(a)).to(dev) for a in (_side(d, norm)[idx], d["y"][idx]))
    P, V = (torch.from_numpy(np.ascontiguousarray(d[k][idx])) for k in ("patch", "view"))          # 大的留在内存里，一批一批送过去：8 GB 的显卡也放得下
    known = ~torch.isnan(Y)
    Y = torch.nan_to_num(Y)
    weight = known.float() * torch.tensor([1.0, 0.5, 1.0], device=dev)
    weight[~known[:, 1]] *= 0.5                        # 早先慢慢提起来的数据只当参考
    net = build(width, S.shape[1], 0.25).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
    B, n = 512, len(idx)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (n // B))
    half, scaler = torch.autocast(dev, torch.float16, enabled=dev == "cuda"), torch.amp.GradScaler(dev, enabled=dev == "cuda")          # 显卡上用半精度，快一倍
    sx, sy = torch.ones(S.shape[1], device=dev), torch.ones(S.shape[1], device=dev)
    sx[FLIP_X], sy[FLIP_Y] = -1.0, -1.0
    for _ in range(epochs):
        net.train()
        order = torch.randperm(n, device=dev)
        for i in range(n // B):
            b = order[i * B : (i + 1) * B]
            at = b.cpu()
            p, v, s = P[at].to(dev).float() / 127, V[at].to(dev).float() / 127, S[b]
            fy, fx = torch.rand(B, device=dev) < 0.5, torch.rand(B, device=dev) < 0.5
            p, v, s = torch.where(fy[:, None, None, None], p.flip(2), p), torch.where(fy[:, None, None, None], v.flip(3), v), torch.where(fy[:, None], s * sy, s)
            p = torch.where(fx[:, None, None, None], p.reshape(B, 3, 7, 33, 20).flip(2).reshape(B, 21, 33, 20), p)
            v, s = torch.where(fx[:, None, None, None], v.flip(2), v), torch.where(fx[:, None], s * sx, s)
            with half:
                z = net(p, v, s)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(z.float(), Y[b], reduction="none") * weight[b]).sum() / weight[b].sum().clamp(min=1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return net.eval().cpu(), norm


def predict(net, norm, d: dict, idx: np.ndarray) -> np.ndarray:
    import torch

    dev = "cuda" if os.environ.get("DEVICE") == "cuda" else "cpu"
    net, side, out = net.to(dev), _side(d, norm), []
    sy = torch.ones(side.shape[1], device=dev)
    sy[FLIP_Y] = -1.0
    with torch.inference_mode():
        for i in range(0, len(idx), 2048):
            b = idx[i : i + 2048]
            p, v, s = torch.tensor(np.asarray(d["patch"][b])).to(dev).float() / 127, torch.tensor(np.asarray(d["view"][b])).to(dev).float() / 127, torch.tensor(side[b]).to(dev)
            out.append(((net(p, v, s) + net(p.flip(2), v.flip(3), s * sy)) / 2).cpu().numpy())
    net.cpu()
    return np.concatenate(out)


def fit_curves(d: dict, idx: np.ndarray, knots: int = 6, l2: float = 3.0) -> dict:
    """可加逻辑回归：每个特征一条分段线性曲线，相加后过 sigmoid。"""
    X, y = d["feat"][idx].astype(np.float64), d["y"][idx, 0].astype(np.float64)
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
    import torch

    out = {}
    for part, names in ((net.near, ("c0", "c1", "c2", "c3")), (net.wide, ("v0", "v1", "v2"))):
        layers = list(part)
        pairs = [(a, b) for a, b in zip(layers, layers[1:]) if isinstance(a, torch.nn.Conv2d)]
        for k, (conv, bn) in zip(names, pairs):
            w, b = conv.weight.detach().numpy(), conv.bias.detach().numpy()
            g = bn.weight.detach().numpy() / np.sqrt(bn.running_var.numpy() + bn.eps)
            out[k + "w"] = (w * g[:, None, None, None]).transpose(2, 3, 1, 0).reshape(-1, len(g)).astype(np.float32)
            out[k + "b"] = ((b - bn.running_mean.numpy()) * g + bn.bias.detach().numpy()).astype(np.float32)
    for i, layer in enumerate((net.head[1], net.head[4], net.head[6])):
        out[f"f{i}w"], out[f"f{i}b"] = layer.weight.detach().numpy().T.astype(np.float32), layer.bias.detach().numpy().astype(np.float32)
    return {**out, "mid": norm[0].astype(np.float32), "scale": norm[1].astype(np.float32)}


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    rank = np.empty(len(p))
    rank[np.argsort(p)] = np.arange(len(p))
    n1 = y.sum()
    return float((rank[y > 0].sum() - n1 * (n1 - 1) / 2) / max(1.0, n1 * (len(y) - n1)))


def report(d: dict, p: np.ndarray, rows: np.ndarray, title: str) -> None:
    """p: (N, 3) 预测的概率。rows: 看哪些抓取。"""
    y, g, p = d["y"][rows], d["group"][rows], p[rows]
    edge = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    print(f"{title}：{len(edge)} 个物体，{len(rows)} 次抓取，夹住搬走 {y[:, 0].mean() * 100:.0f}%，碰动别的 {y[:, 1].mean() * 100:.0f}%，有东西掉下去 {y[:, 2].mean() * 100:.0f}%")
    for j, name in enumerate(("夹住搬走", "碰动别的", "掉下木板")):
        if y[:, j].min() < y[:, j].max():
            cut = ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)) if j == 0 else ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.01))
            bins = " ".join(f"{y[(p[:, j] >= a) & (p[:, j] < b), j].mean() * 100:.0f}" for a, b in cut if ((p[:, j] >= a) & (p[:, j] < b)).sum() > 20)
            print(f"  {name} AUC {_auc(p[:, j], y[:, j]):.3f}  各分数段实际 {bins}")
    order = np.argsort(d["scene"][rows], kind="stable")
    first = np.split(order, np.flatnonzero(np.diff(d["scene"][rows][order])) + 1)
    for name, u in (("随便挑", np.random.default_rng(0).random(len(p))), ("原来的公式", d["old"][rows]), ("只看夹得住", p[:, 0]), ("夹得住 - 1×掉下去", p[:, 0] - p[:, 2]), ("夹得住 - 2×掉下去 - 0.1×碰动", p[:, 0] - 2 * p[:, 2] - 0.1 * p[:, 1])):
        best = np.array([y[a + np.argmax(u[a:b])] for a, b in zip(edge, np.r_[edge[1:], len(g)])])
        lead = np.array([y[i[np.argmax(u[i])]] for i in first])
        print(f"  按「{name}」挑：每个物体挑一种，成功 {best[:, 0].mean() * 100:.1f}%，碰动别的 {best[:, 1].mean() * 100:.1f}%，掉下去 {best[:, 2].mean() * 100:.1f}%；整堆里只挑最好的一种，{lead[:, 0].mean() * 100:.1f}%、{lead[:, 1].mean() * 100:.1f}%、{lead[:, 2].mean() * 100:.1f}%")


def main() -> None:
    import torch

    job, folder = sys.argv[1], Path(sys.argv[2])
    if job == "prep":
        return prepare(folder, sys.argv[3:])
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    d, epochs = load(folder), int(os.environ.get("EPOCHS", "16"))
    if job == "cv":
        k, fold = int(sys.argv[3]), folds(d)
        test = np.flatnonzero(fold == k)
        net, norm = train(d, np.flatnonzero(fold != k), epochs=epochs)
        np.save(folder / f"cv_{k}.npy", predict(net, norm, d, test))
    elif job == "report":
        fold, p, have = folds(d), np.zeros((len(d["y"]), 3)), np.zeros(len(d["y"]), bool)
        for k in range(5):
            if (folder / f"cv_{k}.npy").exists():
                p[fold == k], have[fold == k] = np.load(folder / f"cv_{k}.npy"), True
        p = 1.0 / (1.0 + np.exp(-p))
        for kind, title in ((2, "倒成一堆"), (1, "紧挨着"), (0, "单个"), (3, "靠着木板边")):
            if not (have & (d["kind"] == kind)).any():
                continue
            report(d, p, np.flatnonzero(have & (d["kind"] == kind)), title)
    elif job == "curves":
        m = fit_curves(d, np.flatnonzero(d["kind"] >= 0))
        (ROOT / "src/anygrasp_real/grasp_quality.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"用 {m['trials']} 次抓取拟合了 {len(m['curves'])} 条曲线")
    elif job == "fit":
        k = int(sys.argv[3])
        net, norm = train(d, np.arange(len(d["y"])), epochs=epochs, seed=100 + k)
        np.savez(folder / f"net_{k}.npz", **export(net, norm))
        np.save(folder / f"check_{k}.npy", predict(net, norm, d, np.arange(300)))
    elif job == "join":
        nets = [np.load(p) for p in sorted(folder.glob("net_*.npz"))]
        to = Path(os.environ.get("OUT", ROOT / "src/anygrasp_real/grasp_net.npz"))
        np.savez_compressed(to, count=len(nets), **{f"{i}/{k}": z[k] for i, z in enumerate(nets) for k in z.files})
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from anygrasp_real.grasp_net import GraspNet

        p = GraspNet(to)(np.asarray(d["patch"][:300]) / np.float32(127), np.asarray(d["view"][:300]) / np.float32(127), d["context"][:300], d["feat"][:300])
        want = 1.0 / (1.0 + np.exp(-np.mean([np.load(folder / f"check_{i}.npy") for i in range(len(nets))], axis=0)))
        print(f"{len(nets)} 个网络，numpy 和 torch 的结果最多差 {np.abs(p - want).max():.1e}")


if __name__ == "__main__":
    main()
