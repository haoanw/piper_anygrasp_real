"""训练"挑轮廓"的第二种网络（src/anygrasp_real/outline_net.py 里的 SceneNet）：同一张照片里的候选轮廓互相参考着打分。

  python tools/train_scene.py prep <照片目录> <输出 npz> [进程数]          算好每个候选的特征、小图和正确答案。照片目录和 train_outlines.py 用的一样
  DEVICE=cuda python tools/train_scene.py fit <输出 npz> <数据 npz ...>    训练。数据后面写 *4：这一份每个样本按 4 倍算（真机照片少）
                                                                           COLOR=0 不看颜色；NETS=2 训练几个；SEED=0；EPOCHS=24
  python tools/train_scene.py join <输出 npz> <网络 npz ...>               几次训练的合成一个
  python tools/train_scene.py exam <网络 npz> <数据 npz ...>               和 OutlineNet 一起投票，看物体认对多少、多出多少不对的

8 GB 的显卡够用，4500 张照片每个网络 4~6 分钟。
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if os.environ.get("DEVICE") != "cuda":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import train_outlines as T  # noqa: E402

from anygrasp_real import outline_net as O  # noqa: E402
from anygrasp_real import segment as S  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402

SIZE = (40, 192, 3)                 # 卷积宽度、每个候选用多长的向量表示、互相参考几层
B = 16                              # 一次几张照片
DARK = 0.25                         # 训练时这么多比例的照片不给颜色，免得它太信颜色


def prepare_one(path: Path) -> tuple | None:
    try:
        view, out, height, blocked, truth = T.load(path)
        z = np.load(path)
    except Exception as e:                      # 没写完的照片
        print("跳过", path.name, type(e).__name__, flush=True)
        return None
    cfg = load_bench_config()
    if "board" in z:
        cfg.place_board(*z["board"][:3])
    c = S.candidates(view, cfg, out, height, blocked)
    if not c.outlines:
        return None
    M = np.stack([o.mask for o in c.outlines])
    x = O.describe(M, *(np.array([getattr(o, f) for o in c.outlines], np.float32) for f in ("score", "stable", "votes")), height, c.lab, blocked, c.board, c.wood)
    iou = T.overlap(list(M), truth)
    flat = M.reshape(len(M), -1).astype(np.float32)
    some = len(truth) > 0
    return {
        "x": x, "iou": iou.max(1) if some else np.zeros(len(M)), "which": iou.argmax(1) if some else np.zeros(len(M), int), "area": flat.sum(1), "inter": (flat @ flat.T).ravel(),
        "n": [len(M)], "there": [len(truth)], "name": [path.stem], "pic": O.pictures(M, height, np.isfinite(height) & ~blocked, c.lab),
    }


def prepare(folder: str, out: str, workers: int) -> None:
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(prepare_one, sorted(Path(folder).glob("*.npz")), chunksize=4) if r is not None]
    np.savez(out, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
    print(f"{Path(folder).name}: {len(rows)} 张照片，{sum(r['n'][0] for r in rows)} 个候选，{sum(r['there'][0] for r in rows)} 个物体", flush=True)


class Photos:
    """一份整理好的数据。"""

    def __init__(self, path: str, dev: str) -> None:
        import torch

        name, _, times = path.partition("*")
        z = np.load(name)
        self.d = {k: z[k] for k in z.files}
        self.n = self.d["n"].astype(np.int64)
        self.a, b = np.r_[0, np.cumsum(self.n)], np.r_[0, np.cumsum(self.n**2)]
        area = self.d["area"].astype(np.float32)
        self.pic, self.x = torch.from_numpy(self.d["pic"]).to(dev), torch.tensor(self.d["x"].astype(np.float32)).to(dev)
        self.y = torch.tensor(np.clip((self.d["iou"] - 0.55) / 0.30, 0, 1).astype(np.float32)).to(dev)
        self.w = torch.tensor(np.sqrt(np.minimum(area, 3000.0) / 300.0)).clamp(0.4, 3.0).to(dev) * float(times or 1.0)
        self.pair = [torch.from_numpy(O.pairs(area[self.a[i] : self.a[i + 1]], self.d["inter"][b[i] : b[i + 1]].reshape(n, n))) for i, n in enumerate(self.n)]


def batch(shots: list[tuple[Photos, int]], dev: str) -> tuple:
    import torch

    n = [int(s.n[i]) for s, i in shots]
    pair, pad = torch.zeros(len(n), max(n), max(n), 5), torch.ones(len(n), max(n), dtype=torch.bool)
    for j, (s, i) in enumerate(shots):
        pair[j, : n[j], : n[j]], pad[j, : n[j]] = s.pair[i], False
    at = (torch.from_numpy(np.repeat(np.arange(len(n)), n)).to(dev), torch.from_numpy(np.concatenate([np.arange(k) for k in n])).to(dev))
    return *(torch.cat([getattr(s, f)[s.a[i] : s.a[i + 1]] for s, i in shots]) for f in ("pic", "x", "y", "w")), pair.to(dev), pad.to(dev), at


def train(sets: list[Photos], color: bool, seed: int, epochs: int, dev: str) -> dict[str, np.ndarray]:
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.concatenate([s.d["x"] for s in sets])
    lo, mid, hi = np.quantile(X, [0.03, 0.5, 0.97], axis=0)
    mid, scale = mid.astype(np.float32), np.maximum((hi - lo) / 3.0, np.maximum(X.std(0) * 0.5, 1e-3)).astype(np.float32)
    m, sc = torch.from_numpy(mid).to(dev), torch.from_numpy(scale).to(dev)
    net = O.scene_model(*SIZE).to(dev)
    shots = [(s, i) for s in sets for i in range(len(s.n))]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(shots) // B))
    half, scaler = torch.autocast(dev, torch.float16, enabled=dev == "cuda"), torch.amp.GradScaler(dev, enabled=dev == "cuda")
    for _ in range(epochs):
        net.train()
        order = rng.permutation(len(shots))
        for j in range(len(shots) // B):
            pic, x, y, w, pair, pad, at = batch([shots[k] for k in order[j * B : (j + 1) * B]], dev)
            each = lambda *n: torch.rand(B, *n, device=dev)[at[0]][..., None, None]                 # noqa: E731, B023  一张照片里的候选用同一个随机数
            x = ((x - m) / sc).clamp(-4, 4) + 0.05 * torch.randn_like(x)
            pic = pic.float() / 127
            for dim in (2, 3):
                pic = torch.where(each(1) < 0.5, pic.flip(dim), pic)
            pic = torch.where(each(1) < 0.5, pic.transpose(2, 3), pic)
            rough = torch.randn(B, 5, device=dev)[at[0]][..., None, None]
            tint = pic[:, 3:] * torch.exp(0.4 * rough[:, :4]) * (each(1) > DARK) if color else torch.zeros_like(pic[:, 3:])          # 颜色深浅随机
            high = pic[:, 1:2] + 0.016 * rough[:, 4:] * pic[:, 2:3]                                                                 # 高度整体差 2 mm 左右
            with half:
                alone, both = net(torch.cat([pic[:, :1], high, pic[:, 2:3], tint], 1).clamp(-1, 1), x, pair, pad, at)
            loss = sum(k * (binary_cross_entropy_with_logits(z.float(), y, reduction="none") * w).mean() for k, z in ((1.0, both), (0.5, alone)))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
    return {"size": np.array([*SIZE, int(color)]), "mid": mid, "scale": scale, **{f"w/{k}": v.cpu().numpy() for k, v in net.state_dict().items()}}


def save(out: str, nets: list[dict[str, np.ndarray]]) -> None:
    np.savez_compressed(out, count=len(nets), **{f"{i}/{k}": v.astype(np.float16) if v.dtype == np.float32 and k.startswith("w/") else v for i, net in enumerate(nets) for k, v in net.items()})


def fit(out: str, paths: list[str]) -> None:
    dev = "cuda" if os.environ.get("DEVICE") == "cuda" else "cpu"
    sets, nets = [Photos(p, dev) for p in paths], []
    for k in range(int(os.environ.get("NETS", "2"))):
        t = time.time()
        nets.append(train(sets, os.environ.get("COLOR", "1") != "0", 10 * int(os.environ.get("SEED", "0")) + k, int(os.environ.get("EPOCHS", "24")), dev))
        save(out, nets)
        print(f"{out}: 第 {k + 1} 个，{sum(len(s.n) for s in sets)} 张照片，{time.time() - t:.0f} 秒", flush=True)


def join(out: str, paths: list[str]) -> None:
    save(out, nets := [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}/")} for z in map(np.load, paths) for i in range(int(z["count"]))])
    print(f"{out}: {len(nets)} 个")


def exam(path: str, sets: list[str]) -> None:
    dev = "cuda" if os.environ.get("DEVICE") == "cuda" else "cpu"
    old, new = O.OutlineNet(Path(os.environ.get("OLD", O.WEIGHTS))), O.SceneNet(Path(path))
    for p in sets:
        d = dict(np.load(p))
        a, q = d["area"].astype(np.float32), T.part(d, np.arange(len(d["n"])))
        one = old.logit(d["x"].astype(np.float32))
        two = np.concatenate([new.logit(d["pic"][r], d["x"][r], a[r], inter, dev) for r, inter, _ in T.photos(d)])
        line = []
        for name, z in (("只用 OutlineNet", one), ("只用 SceneNet", two), ("一起投票", (1.0 - O.SCENE_SHARE) * one + O.SCENE_SHARE * two)):
            hit, extra = T.right(q, 1.0 / (1.0 + np.exp(-z)))
            there, shots = int(d["there"].sum()), len(d["n"])
            line.append(f"{name} {100 * hit:.1f}% 多 {extra:.2f} F1 {200 * hit * there / (hit * there + extra * shots + there):.1f}")
        print(f"{Path(p).stem} {len(d['n'])} 张 {int(d['there'].sum())} 个物体：" + "；".join(line), flush=True)


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "prep":
        prepare(rest[0], rest[1], int(rest[2]) if len(rest) > 2 else 4)
    else:
        {"fit": fit, "join": join, "exam": exam}[job](rest[0], rest[1:])
