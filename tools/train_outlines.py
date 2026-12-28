"""训练"挑轮廓"的网络（src/anygrasp_real/outline_net.py）：SAM 给的这个轮廓，是不是正好一个完整的物体。

数据是仿真照片：每张里有 SAM 的全部答案和每个物体的真实轮廓，见 load()。只用 CPU。
  python tools/train_outlines.py prep <npz 的目录> <输出 npz> [几个进程]     算好每个候选轮廓的特征和正确答案
  python tools/train_outlines.py fit <特征 npz ...>                          训练，存到 src/anygrasp_real/outline_net.npz
  python tools/train_outlines.py join <输出> <网络> <网络> ...                几次训练的合成一个，一起投票
  python tools/train_outlines.py test <npz 的目录> [几个进程]                 挑一遍，和真实轮廓比
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from anygrasp_real import segment as S  # noqa: E402
from anygrasp_real.cameras import CameraView  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.outline_net import WEIGHTS, OutlineNet, choose, describe  # noqa: E402

SMALLEST = 60          # 露出来不到这么多像素的不算
LOG_AREA, LOG_WIDTH = 5, 9          # describe() 里跟大小有关的两个特征
GROWN, GROW_TO = 0.3, 2.5           # 训练时把这么多比例的样本当成大了 1~2.5 倍的东西。仿真里没有大件，不这样它就会以为大的都是一堆


def load(path: Path) -> tuple:
    """(相机画面, SAM 的轮廓, 高度图, 手臂遮挡, 真实轮廓)。"""
    z = np.load(path)
    rgb = z["rgb"]
    H, W = rgb.shape[:2]
    mask = lambda b: np.unpackbits(b, count=H * W).reshape(H, W).astype(bool)          # noqa: E731
    height = np.where(z["height"] == -32768, np.nan, z["height"] / 10000.0).astype(np.float32)
    view = CameraView("cam_high", "", rgb, np.zeros((H, W), np.float32), *(float(v) for v in z["cam"]), z["T"])
    out = [S.Outline(mask(b), float(s), float(t), tuple(int(x) for x in v)) for b, s, t, v in zip(z["bits"], z["score"], z["stable"], z["votes"])]
    return view, out, height, mask(z["blocked"]), [m for m in map(mask, z["truth"]) if m.sum() >= SMALLEST]


def overlap(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """两组轮廓两两的重合度 (len(a), len(b))。"""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    x, y = (np.stack(m).reshape(len(m), -1).astype(np.float32) for m in (a, b))
    inter = x @ y.T
    return inter / np.maximum(x.sum(1)[:, None] + y.sum(1)[None] - inter, 1.0)


def features(path: Path) -> tuple | None:
    view, out, height, blocked, truth = load(path)
    cfg = load_bench_config()
    if "board" in (z := np.load(path)):          # 真机照片：木板当时挪到了哪里
        cfg.place_board(*z["board"][:3])
    c = S.candidates(view, cfg, out, height, blocked)
    if not c.outlines:
        return None
    masks = np.stack([o.mask for o in c.outlines])
    x = describe(masks, *(np.array([getattr(o, f) for o in c.outlines], dtype=np.float32) for f in ("score", "stable", "votes")), height, c.lab, blocked, c.board, c.wood)
    flat = masks[:, ::2, ::2].reshape(len(masks), -1).astype(np.float32)
    iou = overlap(list(masks), truth) if truth else np.zeros((len(masks), 1))          # 空木板上的都是假的
    return x, iou.max(1), iou.argmax(1), np.maximum(flat.sum(1), 1.0), flat @ flat.T, len(truth), path.stem


def prepare(folder: str, out: str, workers: int) -> None:
    files = sorted(Path(folder).glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(features, files, chunksize=4) if r is not None]
    n = np.array([len(r[0]) for r in rows])
    np.savez(out, x=np.concatenate([r[0] for r in rows]), iou=np.concatenate([r[1] for r in rows]), which=np.concatenate([r[2] for r in rows]), area=np.concatenate([r[3] for r in rows]),
             inter=np.concatenate([r[4].ravel() for r in rows]), n=n, there=np.array([r[5] for r in rows]), name=np.array([r[6] for r in rows]))
    print(f"{len(rows)} 张照片，{n.sum()} 个候选轮廓，{sum(r[5] for r in rows)} 个物体")


def photos(d: dict):
    """逐张照片：(候选轮廓的行号, 两两重叠的面积, 有几个物体)。"""
    a, b = np.r_[0, np.cumsum(d["n"])], np.r_[0, np.cumsum(d["n"] ** 2)]
    for i, m in enumerate(d["n"]):
        yield np.arange(a[i], a[i + 1]), d["inter"][b[i] : b[i + 1]].reshape(m, m), int(d["there"][i])


def right(d: dict, p: np.ndarray, **kw) -> tuple[float, float]:
    """按这样的打分去挑：(多少物体的轮廓挑对了, 每张照片多出来几个不对的)。"""
    hit = extra = there = shots = 0
    for rows, inter, n in photos(d):
        got = choose(p[rows], d["area"][rows], inter, **kw)
        found = {int(d["which"][rows[i]]) for i in got if d["iou"][rows[i]] > 0.75}
        hit, there, shots, extra = hit + len(found), there + n, shots + 1, extra + len(got) - len(found)
    return hit / there, extra / shots


def part(d: dict, keep: np.ndarray) -> dict:
    """只留这些照片。"""
    a, b = np.r_[0, np.cumsum(d["n"])], np.r_[0, np.cumsum(d["n"] ** 2)]
    rows = np.concatenate([np.arange(a[i], a[i + 1]) for i in keep]) if len(keep) else np.zeros(0, int)
    return {"n": d["n"][keep], "there": d["there"][keep], "inter": np.concatenate([d["inter"][b[i] : b[i + 1]] for i in keep]), "rows": rows, **{k: d[k][rows] for k in ("x", "which", "area", "iou")}}


def fit(paths: list[str], count: int = 4) -> None:
    """路径后面跟 *3 就是这一份每个样本按 3 倍算（真机照片少，要多算几倍）；跟 ? 就是只拿来考，不训练。"""
    import torch

    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    times = [0.0 if p.endswith("?") else float(p.split("*")[1]) if "*" in p else 1.0 for p in paths]
    paths = [p.rstrip("?").split("*")[0] for p in paths]
    sets = [dict(np.load(p)) for p in paths]
    d = {k: np.concatenate([s[k] for s in sets]) for k in ("x", "iou", "which", "area", "inter", "n", "there")}
    photo, origin = np.repeat(np.arange(len(d["n"])), d["n"]), np.repeat(np.arange(len(sets)), [len(s["n"]) for s in sets])
    counts = np.array(times, np.float32)[origin][photo]
    held = (photo % 6 == 5) | (counts == 0)
    target = np.clip((d["iou"] - 0.55) / 0.30, 0.0, 1.0).astype(np.float32)
    lo, mid, hi = np.quantile(d["x"], [0.03, 0.5, 0.97], axis=0)
    scale = np.maximum((hi - lo) / 3.0, np.maximum(d["x"].std(0) * 0.5, 1e-3))
    X, Y = torch.tensor(np.clip((d["x"] - mid) / scale, -4, 4).astype(np.float32)), torch.tensor(target)
    weight = torch.tensor(np.sqrt(np.minimum(d["area"], 3000.0) / 300.0).astype(np.float32)).clamp(0.4, 3.0) * torch.tensor(np.maximum(counts, 0.0))
    nets, check, grown = [], np.zeros(len(target)), float(os.environ.get("GROWN", GROWN))
    for k in range(count):
        torch.manual_seed(k)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 96), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(96, 48), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(48, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-2)
        idx, B, epochs = torch.tensor(np.flatnonzero(~held if os.environ.get("ALL") != "1" else counts > 0)), 256, int(os.environ.get("EPOCHS", "40"))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(idx) // B))
        for _ in range(epochs):
            net.train()
            order = idx[torch.randperm(len(idx))]
            for i in range(len(idx) // B):
                b = order[i * B : (i + 1) * B]
                x = X[b] + 0.05 * torch.randn(B, X.shape[1])
                bigger = torch.rand(B) * np.log(GROW_TO) * (torch.rand(B) < grown)
                for f, by in ((LOG_AREA, 2.0), (LOG_WIDTH, 1.0)):
                    x[:, f] = torch.clamp(x[:, f] + by * bigger / float(scale[f]), max=4.0)
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], Y[b], reduction="none") * weight[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.inference_mode():
            check += net(X)[:, 0].numpy() / count
        nets.append({"mid": mid.astype(np.float32), "scale": scale.astype(np.float32), **{f"f{i}{c}": (a.detach().numpy().T if c == "w" else a.detach().numpy()).astype(np.float32) for i, layer in enumerate((net[0], net[3], net[6])) for c, a in (("w", layer.weight), ("b", layer.bias))}})
    np.savez_compressed(os.environ.get("OUT", WEIGHTS), count=count, **{f"{i}/{k}": v for i, net in enumerate(nets) for k, v in net.items()})
    p = 1.0 / (1.0 + np.exp(-check))
    print(f"{len(d['n'])} 张照片，{len(target)} 个候选；和 numpy 版最多差 {np.abs(OutlineNet()(d['x']) - p).max():.1e}")
    # 只在没训练过的上面看：每份留出的六分之一，和只拿来考的
    out = [np.flatnonzero((origin == i) & ((np.arange(len(d["n"])) % 6 == 5) | (times[i] == 0))) for i in range(len(sets))]
    for name, keep in zip(paths, out):
        sub = part(d, keep)
        q = p[sub["rows"]]
        line = "  ".join(f"{least}/{w}: %.3f %.2f" % right(sub, q, least=least, power=w) for least in (0.2, 0.3, 0.4) for w in (0.25, 0.75))
        print(f"{Path(name).stem} {len(keep)} 张：最好 %.3f %.2f；门槛/面积次方 → 对的比例、每张多几个：{line}" % right(sub, np.clip((sub["iou"] - 0.55) / 0.30, 0.0, 1.0)))


def join(out: str, paths: list[str]) -> None:
    """几次训练的合成一个：单独一次差几个多半是运气，一起投票更稳。"""
    nets = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}/")} for z in map(np.load, paths) for i in range(int(z["count"]))]
    np.savez_compressed(out, count=len(nets), **{f"{i}/{k}": v for i, net in enumerate(nets) for k, v in net.items()})
    print(f"{out}: {len(nets)} 个")


def check(path: Path) -> tuple[list, int]:
    view, out, height, blocked, truth = load(path)
    got, _ = S.split_objects(view, load_bench_config(), out, height, blocked)
    iou = overlap(truth, got)
    return [(int(t.sum()), float(iou[i].max()) if got else 0.0) for i, t in enumerate(truth)], sum(iou[:, j].max() <= 0.75 for j in range(len(got))) if truth else len(got)


def test(folder: str, workers: int) -> None:
    files = sorted(Path(folder).glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(check, files, chunksize=4))
    for name, some in (("全部", lambda px: True), ("大的", lambda px: px > 800), ("小的", lambda px: px <= 800)):
        s = [v for r, _ in rows for px, v in r if some(px)]
        print(f"{name} {len(s)} 个物体，轮廓对的 {100 * np.mean([v > 0.75 for v in s]):.1f}%")
    print(f"{len(rows)} 张照片，每张多出 {np.mean([e for _, e in rows]):.2f} 个不对的轮廓")


if __name__ == "__main__":
    job, *rest = sys.argv[1:]
    if job == "prep":
        prepare(rest[0], rest[1], int(rest[2]) if len(rest) > 2 else 8)
    elif job == "fit":
        fit(rest)
    elif job == "join":
        join(rest[0], rest[1:])
    else:
        test(rest[0], int(rest[1]) if len(rest) > 1 else 8)
