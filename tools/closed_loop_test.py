"""整套流程的离线测试：渲染照片 → 识别、选抓法、规划 → 物理仿真里抓、搬、放 → 接着抓下一个，直到木板清空。

用法：python tools/closed_loop_test.py <第几份>/<共几份> <输出 jsonl> [single|many|flow|crowded|heap|edge]
single 是一个物体，many 是散开的 2~4 个，flow 是散开的 5~8 个，crowded 是紧挨着的 5~8 个，heap 是倒成一堆、互相压着的 5~8 个（整堆都拍得到），
edge 也是一堆，但随便倒在哪，可能有一部分在画面外。
PICKS=1 时像人在网页上点选一样，按随便的顺序一个个指定，不让程序自己挑先抓哪个。PICKS=half 时只点一半，看另一半有没有被碰动、带走。
每做完一个场景写一行；超过 BENCH_SECONDS（默认 55 秒）就不再开新场景。SPEED 是速度百分比，默认 50。
仿真里有自己的时钟：手臂走路、手指张合、拍照、后台计算都要花时间，所以"几秒一个"和真机差不多。
默认用渲染时的真实轮廓代替 SAM（不占显卡）；SAM=1 时用真正的 SAM。
AIM=0 时抓之前不看夹爪，用来比较这一步有没有用。
MEDDLE=0.3 时有个捣乱的人：每次抓，有三成可能在手伸过去的路上，把正要抓的东西挪开 3~9 厘米、转个方向。
CALIB_MM=5 时把标定误差从默认的 3 mm（水平、每个方向的标准差）改成 5 mm，用来看成功率对标定有多敏感。
物体默认是留作考试的扫描物体（没参与过训练）；OBJECTS=robotwin 时用本机模型库，OBJECTS=flat 时用随机的薄片和细杆，OBJECTS=desk 时个头照着真机木板上的东西来，ONLY="名字 名字 ..." 时只用这些。
"""

import dataclasses
import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import simkit as K  # noqa: E402

from anygrasp_real.brain import Brain  # noqa: E402
from anygrasp_real.config import apply, load_bench_config  # noqa: E402
from anygrasp_real.mind import Ready  # noqa: E402
from anygrasp_real.pipeline import PickPipeline, RobotError  # noqa: E402
from anygrasp_real.segment import SensingError  # noqa: E402


def pick_object(rng: np.random.Generator) -> tuple[str, list | None]:
    if os.environ.get("OBJECTS") == "flat":
        return K.made_up_object(rng, ("flat", "rod"))
    if os.environ.get("OBJECTS") == "desk":
        return K.desk_object(rng)
    only = os.environ.get("ONLY", "").split() or (K.NAMES if os.environ.get("OBJECTS") == "robotwin" else [])
    if only:
        name = str(rng.choice(only))
        return name, K.load_parts(name, int(rng.integers(0, 6)))
    return K.random_object(rng, exam=True)


def scatter(cfg, rng: np.random.Generator, count: int) -> list[tuple[str, list, np.ndarray]]:
    """随机挑物体，自然放稳后摆到木板上互不重叠的位置。"""
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    out, boxes = [], []
    while len(out) < count:
        name, parts = pick_object(rng)
        T = K.settle(parts, rng, np.zeros(2), bool(rng.integers(0, 2))) if parts else None
        if T is None:
            continue
        v = np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T + T[:3, 3]
        half = np.ptp(v[:, :2], axis=0) / 2.0
        if half.max() > 0.1075 or v[:, 2].max() > 0.19 or (count > 1 and half.max() > 0.075):
            continue
        for _ in range(30):
            pad = np.minimum(half, 0.06) + 0.005            # 大件可以伸出木板边一点
            xy = rng.uniform([x0 + pad[0], y0 + pad[1]], [x1 - pad[0], y1 - pad[1]])
            if all(np.any(np.abs(xy - c) > half + h + 0.012) for c, h in boxes):
                T = T.copy()
                T[:2, 3] += xy - (v.min(0) + v.max(0))[:2] / 2.0
                out.append((name, parts, T))
                boxes.append((xy, half))
                break
        else:
            if count > 1:
                count -= 1
    return out


def crowd(cfg, rng: np.random.Generator, count: int, cell: float = 0.002, pick=pick_object) -> list[tuple[str, list, np.ndarray]]:
    """随机挑物体，紧挨着摆在一起：相邻两个之间只留 1~8 mm。"""
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    shape = (int((x1 - x0) / cell), int((y1 - y0) / cell))
    taken, out, middle = np.zeros(shape, np.uint8), [], rng.uniform([x0 + 0.09, y0 + 0.08], [x1 - 0.09, y1 - 0.08])
    for _ in range(12 * count):
        if len(out) >= count:
            break
        name, parts = pick(rng)
        T = K.settle(parts, rng, np.zeros(2), bool(rng.integers(0, 2))) if parts else None
        if T is None:
            continue
        v = np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T + T[:3, 3]
        if np.ptp(v[:, :2], axis=0).max() > 0.15 or v[:, 2].max() > 0.19:
            continue
        pts = np.concatenate([p.sample(3000) for p in parts]) @ T[:3, :3].T + T[:3, 3]
        lo = pts[:, :2].min(0)
        ij = np.floor((pts[:, :2] - lo) / cell).astype(int)
        foot = np.zeros(ij.max(0) + 1, np.uint8)
        foot[ij[:, 0], ij[:, 1]] = 1
        foot = cv2.morphologyEx(np.pad(foot, 5), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        room = [n - m for n, m in zip(shape, foot.shape)]
        if min(room) < 1:
            continue
        gap = 2 * int(rng.integers(1, 5)) + 1
        hit = cv2.filter2D(cv2.dilate(taken, np.ones((gap, gap), np.uint8)).astype(np.float32), -1, foot.astype(np.float32), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[: room[0], : room[1]]
        free = np.argwhere(hit < 0.5)
        if not len(free):
            continue
        at = np.array([x0, y0]) + (free + np.array(foot.shape) / 2) * cell
        i, j = free[int(np.argmin(np.linalg.norm(at - middle, axis=1)))]
        taken[i : i + foot.shape[0], j : j + foot.shape[1]] |= foot
        T = T.copy()
        T[:2, 3] += np.array([x0, y0]) + (np.array([i, j]) + 5) * cell - lo
        out.append((name, parts, T))
    return out


def in_picture(view, P: np.ndarray, edge_px: float = 4.0) -> bool:
    """这些点（木板坐标系）是不是全在画面里。"""
    q = (P - view.T_left_cam[:3, 3]) @ view.T_left_cam[:3, :3]
    u, v = view.fx * q[:, 0] / q[:, 2] + view.cx, view.fy * q[:, 1] / q[:, 2] + view.cy
    H, W = view.depth_m.shape
    return bool((np.minimum(np.minimum(u, W - u), np.minimum(v, H - v)) > edge_px).all())


def heap(cfg, rng: np.random.Generator, count: int, pick=pick_object, view=None) -> list[tuple[str, list, np.ndarray]]:
    """几个物体倒成一堆，互相压着、靠着。view: 给了相机画面，就要整堆都拍得到。"""
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    about = np.array([[x, y, 0.08] for x in (-0.05, 0.05) for y in (-0.05, 0.05)])
    while True:
        things: list[tuple[str, list]] = []
        while len(things) < count:
            name, parts = pick(rng)
            if parts:
                size = np.sort(np.ptp(np.concatenate([p.vertices for p in parts]), axis=0))
                if size[-1] < 0.15 and size[-2] < 0.11:
                    things.append((name, parts))
        xy = rng.uniform([x0 + 0.11, y0 + 0.09], [x1 - 0.11, y1 - 0.09])
        while view is not None and not in_picture(view, about + [*xy, 0.0]):
            xy = rng.uniform([x0 + 0.11, y0 + 0.09], [x1 - 0.11, y1 - 0.09])
        poses = K.heap(cfg, [p for _, p in things], rng, xy, float(rng.uniform(0.075, 0.10)))
        if poses is None:
            continue
        all_of = [np.concatenate([p.vertices for p in parts]) @ T[:3, :3].T + T[:3, 3] for (_, parts), T in zip(things, poses)]
        if max(P[:, 2].max() for P in all_of) < 0.22 and (view is None or all(in_picture(view, P) for P in all_of)):
            return [(name, parts, T) for (name, parts), T in zip(things, poses)]


KINDS = ("single", "many", "flow", "crowded", "heap", "edge")          # edge: 也是一堆，但可能有一部分在画面外


class AfterAWhile:
    """仿真时间到了才有的结果。"""

    def __init__(self, arm, at: float, make) -> None:
        self.arm, self.at, self.make, self._asked = arm, at, make, None

    def done(self) -> bool:
        if self.arm.clock == self._asked:             # 连着问两次，时间都没动：还没接管手臂，没人让时间往前走，这里自己走
            self.arm.rest(0.02)
        self._asked = self.arm.clock
        return self.arm.clock >= self.at - 1e-9

    def result(self):
        return self.make()


class AtOnce:
    """代替主流程里看照片的后台线程：仿真的手臂和画面不能两个线程一起用，当场算完。"""

    def submit(self, fn, *args) -> Ready:
        return Ready.of(fn, *args)


class SimMind:
    """后台那个"看和想"的进程：一件一件来，每件花多少仿真时间按显卡上量过的算。来回传的东西都复制一份，和真的隔着进程一样。"""

    SECONDS = {"see": 1.3, "next": 1.0, "glance": 0.08, "draw": 0.12}

    def __init__(self, cfg, arm) -> None:
        self.brain, self.arm, self.free_at = Brain(cfg), arm, 0.0

    def ask(self, what: str, *args, **kw) -> AfterAWhile:
        args, kw = pickle.loads(pickle.dumps((args, kw)))
        r = Ready.of(getattr(self.brain, what), *args, **kw)
        if r.error is None:
            r = Ready(pickle.loads(pickle.dumps(r.value)))
        self.free_at = max(self.free_at, self.arm.clock) + self.SECONDS.get(what, 0.0)
        return AfterAWhile(self.arm, self.free_at, r.result)


class Photographer:
    """仿真里的相机：手臂在哪就画在哪。"""

    def __init__(self, bench: "Bench", world, arm, rng: np.random.Generator, checker) -> None:
        self.bench, self.world, self.arm, self.rng, self.checker = bench, world, arm, rng, checker
        self.scene = int(rng.integers(1 << 30))
        self.masks: dict[int, np.ndarray] = {}       # 最近那张照片里，仿真里第几个物体占哪些像素
        self.cut: list[bool] = []         # 第一张照片里，物体有没有被画面边缘切掉一部分

    def __call__(self) -> dict:
        b, arm, cfg = self.bench, self.arm, self.bench.cfg
        parked, clear = (np.abs(arm.q - q).max() < 0.08 for q in (cfg.left_arm.park, cfg.left_arm.look))
        views, masks = K.render_views(cfg, b.bg_arm if parked else b.bg_clear, self.world.on_board(), b.base, self.rng, scene=self.scene)
        if not parked and not clear:
            w = arm.read()[1]
            limbs = [p for name, p in self.checker.arm_points(arm.q, w).items() if name not in ("link7", "link8")]
            K.paint_arm(views, apply(arm.err @ cfg.T_board_left, np.concatenate(limbs)), self.rng)
            K.paint_gripper(views, arm._pose(arm.q), w, self.checker.camera_body, self.rng)
        if not self.cut:
            self.cut.extend(K.is_cut(m) for m in masks)
        if os.environ.get("SAM") != "1":         # 默认不占显卡：用真实轮廓，边缘随机胀缩 1~2 像素
            K.use_outlines(K.jitter_masks(masks, self.rng))
        self.masks = dict(zip([j for j, w in enumerate(self.world.where) if w == "board"], masks))
        return {n: dataclasses.replace(v, T_left_cam=cfg.T_left_board @ v.T_left_cam) for n, v in views.items()}

    def snap(self, frames: int) -> AfterAWhile:
        """30 帧/秒，加上传输的 0.05 秒。"""
        return AfterAWhile(self.arm, self.arm.clock + 0.05 + frames / 30.0, self)


class Bench:
    """一套固定的背景和配置，按编号生成并跑一个场景。同一个编号每次都是同样的物体和误差。"""

    def __init__(self) -> None:
        self.cfg = load_bench_config()
        self.base = K.load_board_views(self.cfg, K.LIVE / K.BASE_PHOTO)
        self.basket = K.measure_basket(self.cfg, self.base)
        self.bg_arm = K.build_background(self.cfg)                      # 手臂停在停靠位，挡住木板一角
        self.bg_clear = K.without_arm(self.cfg, self.bg_arm, self.base) # 手臂转到拍照位，让开了
        if os.environ.get("LOOK") == "park":
            self.cfg = dataclasses.replace(self.cfg, left_arm=dataclasses.replace(self.cfg.left_arm, look_joint1_deg=None))
        self.seed, self.offset = int(os.environ.get("SEED", "0")), float(os.environ.get("READING_OFFSET_MM", "0")) / 1000.0
        self.calib = float(os.environ.get("CALIB_MM", "3")) / 3.0
        self.bias = np.array([float(x) for x in os.environ.get("CALIB_BIAS_MM", "0,0,0").split(",")]) / 1000.0     # 每个场景都一样的偏差（木板坐标系，真手减算出来的）

    def scene(self, k: int, kind: str):
        """返回 (物体列表, 仿真世界, 手臂, 随机数发生器, 物理参数)。"""
        cfg = self.cfg
        rng = np.random.default_rng([self.seed, k, KINDS.index(kind)])
        count = {"single": 1, "many": int(rng.integers(2, 5)), "flow": int(rng.integers(5, 9)), "crowded": int(rng.integers(5, 9)), "heap": int(rng.integers(5, 9)), "edge": int(rng.integers(5, 9))}[kind]
        items = heap(cfg, rng, count, view=self.base["cam_high"] if kind == "heap" else None) if kind in ("heap", "edge") else (crowd if kind == "crowded" else scatter)(cfg, rng, count)
        phys = {"mu": float(rng.uniform(0.35, 0.65)), "grip_n": float(rng.uniform(4.0, 9.0)), "density": float(rng.uniform(0.6, 1.8))}
        world = K.World(cfg, [(p, T) for _, p, T in items], **phys, basket=self.basket)
        if kind in ("heap", "edge"):
            world.lie_down()
        # 标定误差：同一个场景里不变，所以重试时也还在
        yaw, err = rng.normal(0, np.radians(1.5)) * self.calib, np.eye(4)
        err[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        centre = np.append(np.mean([cfg.board["x_range_m"], cfg.board["y_range_m"]], axis=1), 0.0)
        err[:3, 3] = centre - err[:3, :3] @ centre + rng.normal(0, [0.003, 0.003, 0.002]) * self.calib + self.bias
        return items, world, K.SimArm(cfg, K.PiperKinematics(cfg.left_arm), world, err, self.offset), rng, phys

    def run(self, k: int, kind: str) -> dict:
        cfg = self.cfg
        items, world, arm, rng, phys = self.scene(k, kind)
        lines: list[str] = []
        runs = Path(tempfile.mkdtemp(prefix="pag_loop_"))

        def new_dir() -> Path:
            d = runs / f"{len(list(runs.iterdir())):02d}"
            d.mkdir()
            return d

        if os.environ.get("AIM") == "0":         # 不看夹爪，直接按标定的位置伸下去，用来比较
            PickPipeline._aim = lambda self, arm, plan, *a: (plan.approach_path, plan.lift_path)
        mind = SimMind(cfg, arm)
        camera = Photographer(self, world, arm, rng, mind.brain.checker)
        pipe = PickPipeline(cfg, snap=camera.snap, mind=mind, read_pose=arm.read, open_arm=lambda speed: arm, new_run_dir=new_dir,
                            log=lambda m: lines.append(f"{arm.clock:6.1f} {m}"), save_photos=False)
        pipe.lift_m, pipe._eyes = float(os.environ.get("LIFT_MM", "0")) / 1000.0, AtOnce()
        meddle, person, moved = float(os.environ.get("MEDDLE", "0")), np.random.default_rng([self.seed, k, 77]), []
        if meddle:
            grasp = pipe._grasp

            def on_the_way(arm_, plan, *rest):
                if person.random() < meddle:
                    at = apply(cfg.T_board_left, np.asarray(plan.obj.centroid_left)[None])[0]
                    moved.append(world.shove(at[:2], person))
                return grasp(arm_, plan, *rest)

            pipe._grasp = on_the_way
        phases: list[dict] = []
        note = pipe._note
        pipe._note = lambda *a: (note(*a), phases.append({k: round(t - b, 2) for (_, b), (k, t) in zip(pipe._marks[:-1], pipe._marks[1:])}))
        middle = lambda: [apply(world.pose(j), np.concatenate([q.vertices for q in p]).mean(0)[None])[0, :2] for j, p in enumerate(world.parts)]        # noqa: E731
        t0, trouble, stage, picks, meant, begin = time.time(), "", None, None, [], middle()
        try:
            if how := os.environ.get("PICKS"):            # 像人在网页上点选一样：先看一眼，再按随便的顺序点。1 是全点上，half 是只点一半，另一半不该动
                stage = pipe.see(arm)
                free = [o for o in stage.objects if o["state"] == "free"]
                free = [free[i] for i in rng.permutation(len(free))][: None if how == "1" else max(1, len(free) // 2)]
                picks = [int(o["id"]) for o in free]
                for o in free:                            # 点的是仿真里的第几个
                    inside = cv2.fillPoly(np.zeros((480, 640), np.uint8), [np.array(o["outline"], np.int32)], 1) > 0
                    meant += [int(j) for j, m in camera.masks.items() if m.sum() and (m & inside).sum() > 0.5 * m.sum()]
            res = pipe.run(picks=picks, known=stage, max_attempts=4 * len(items) + 2, speed_percent=int(os.environ.get("SPEED", "50")))
        except (SensingError, RobotError) as exc:
            res, trouble = None, str(exc)
        arm.calm()
        size = lambda p, T: (np.ptp(np.concatenate([q.vertices for q in p]) @ T[:3, :3].T, axis=0) * 1000).round().tolist()  # noqa: E731
        need = [K.object_mass(p) * phys["density"] * 9.81 / (2 * phys["mu"] * phys["grip_n"]) for _, p, _ in items]
        return {
            "k": k, "objects": [n for n, _, _ in items], "sizes": [size(p, T) for _, p, T in items], "where": world.where, "cut": camera.cut,
            "load": [round(v, 2) for v in need],      # 重量 ÷ 最大摩擦力，接近或超过 1 就是物理上夹不住
            "chosen": None if picks is None else len(picks), "attempts": res.attempts if res else 0, "placed": res.placed if res else 0, "lost": res.lost if res else 0, "left": res.left if res else [], "trouble": trouble,
            "clock": round(arm.clock, 1), "each": round(res.seconds, 2) if res else None, "looks": res.looks if res else 0, "phases": phases, "seconds": round(time.time() - t0, 1), "log": lines, "dir": str(runs),
            "meddled": sum(moved),
            "meant": meant, "shift": [round(1000 * float(np.linalg.norm(b - a))) if w == "board" else None for a, b, w in zip(begin, middle(), world.where)],      # 点了哪几个；每个东西挪了多少毫米，离开木板的是 null
        }


def main() -> None:
    part, shards = (int(v) for v in sys.argv[1].split("/"))
    kind = sys.argv[3] if len(sys.argv) > 3 else "single"
    bench = Bench()
    begin, budget = time.time(), float(os.environ.get("BENCH_SECONDS", "55"))
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        for k in range(part, 100000, shards):
            if time.time() - begin > budget:
                break
            row = bench.run(k, kind)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
