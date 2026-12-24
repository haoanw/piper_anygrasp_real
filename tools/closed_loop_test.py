"""整套流程的离线测试：渲染照片 → 识别、选抓法、规划 → 物理仿真里抓、搬、放 → 再拍照核对、重试。

用法：python tools/closed_loop_test.py <第几份>/<共几份> <输出 jsonl> [single|many]
每做完一个场景写一行；超过 BENCH_SECONDS（默认 55 秒）就不再开新场景。
默认用渲染时的真实轮廓代替 SAM（不占显卡）；SAM=1 时用真正的 SAM。
AIM=0 时抓之前不看夹爪，用来比较这一步有没有用。
CALIB_MM=5 时把标定误差从默认的 3 mm（水平、每个方向的标准差）改成 5 mm，用来看成功率对标定有多敏感。
物体默认是留作考试的扫描物体（没参与过训练）；OBJECTS=robotwin 时用本机模型库，OBJECTS=flat 时用随机的薄片和细杆，ONLY="名字 名字 ..." 时只用这些。
"""

import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import simkit as K  # noqa: E402

from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.pipeline import PickPipeline, RobotError  # noqa: E402
from anygrasp_real.segment import SensingError  # noqa: E402


def pick_object(rng: np.random.Generator) -> tuple[str, list | None]:
    if os.environ.get("OBJECTS") == "flat":
        return K.made_up_object(rng, ("flat", "rod"))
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

    def scene(self, k: int, many: bool):
        """返回 (物体列表, 仿真世界, 手臂, 随机数发生器, 物理参数)。"""
        cfg = self.cfg
        rng = np.random.default_rng([self.seed, k, int(many)])
        items = scatter(cfg, rng, int(rng.integers(2, 5)) if many else 1)
        phys = {"mu": float(rng.uniform(0.35, 0.65)), "grip_n": float(rng.uniform(4.0, 9.0)), "density": float(rng.uniform(0.6, 1.8))}
        world = K.World(cfg, [(p, T) for _, p, T in items], **phys, basket=self.basket)
        # 标定误差：同一个场景里不变，所以重试时也还在
        yaw, err = rng.normal(0, np.radians(1.5)) * self.calib, np.eye(4)
        err[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        centre = np.append(np.mean([cfg.board["x_range_m"], cfg.board["y_range_m"]], axis=1), 0.0)
        err[:3, 3] = centre - err[:3, :3] @ centre + rng.normal(0, [0.003, 0.003, 0.002]) * self.calib
        return items, world, K.SimArm(cfg, K.PiperKinematics(cfg.left_arm), world, err, self.offset), rng, phys

    def run(self, k: int, many: bool, arm_type=None) -> dict:
        cfg, base = self.cfg, self.base
        items, world, arm, rng, phys = self.scene(k, many)
        if arm_type is not None:
            arm.__class__ = arm_type
        lines: list[str] = []
        cut: list[bool] = []         # 第一张照片里，物体有没有被画面边缘切掉一部分
        runs = Path(tempfile.mkdtemp(prefix="pag_loop_"))

        def capture() -> dict:
            on = world.on_board()
            bg = self.bg_arm if np.abs(arm.q - cfg.left_arm.park).max() < 0.08 else self.bg_clear
            views, masks = K.render_views(cfg, bg, on, base, rng)
            if np.abs(arm.q - cfg.left_arm.park).max() > 0.08 and np.abs(arm.q - cfg.left_arm.look).max() > 0.08:      # 手在物体上方，相机看得到
                K.paint_gripper(views, arm._pose(arm.q), arm.read()[1], pipe.checker.camera_body, rng)
            if not cut:
                cut.extend(K.is_cut(m) for m in masks)
            if os.environ.get("SAM") != "1":         # 默认不占显卡：用真实轮廓，边缘随机胀缩 1~2 像素
                grow = K.jitter_masks(masks, rng)
                P.sam_board_masks = lambda *a, **k: [m for m in grow if m.sum() >= 50]
            return {n: dataclasses.replace(v, T_left_cam=cfg.T_left_board @ v.T_left_cam) for n, v in views.items()}

        def new_dir() -> Path:
            d = runs / f"{len(list(runs.iterdir())):02d}"
            d.mkdir()
            return d

        if os.environ.get("AIM") == "0":         # 不看夹爪，直接按标定的位置伸下去，用来比较
            PickPipeline._aim = lambda self, arm, plan: (plan.approach_path, plan.lift_path)
        pipe = PickPipeline(cfg, capture=capture, read_pose=arm.read, open_arm=lambda speed: arm, new_run_dir=new_dir, log=lines.append, save_photos=False)
        t0, trouble = time.time(), ""
        try:
            res = pipe.run(max_attempts=4 * len(items) + 2)
        except (SensingError, RobotError) as exc:
            res, trouble = None, str(exc)
        size = lambda p, T: (np.ptp(np.concatenate([q.vertices for q in p]) @ T[:3, :3].T, axis=0) * 1000).round().tolist()  # noqa: E731
        need = [K.object_mass(p) * phys["density"] * 9.81 / (2 * phys["mu"] * phys["grip_n"]) for _, p, _ in items]
        return {
            "k": k, "objects": [n for n, _, _ in items], "sizes": [size(p, T) for _, p, T in items], "where": world.where, "cut": cut,
            "load": [round(v, 2) for v in need],      # 重量 ÷ 最大摩擦力，接近或超过 1 就是物理上夹不住
            "attempts": res.attempts if res else 0, "placed": res.placed if res else 0, "lost": res.lost if res else 0, "left": res.left if res else [], "trouble": trouble,
            "seconds": round(time.time() - t0, 1), "log": lines, "dir": str(runs),
        }


def main() -> None:
    part, shards = (int(v) for v in sys.argv[1].split("/"))
    many = len(sys.argv) > 3 and sys.argv[3] == "many"
    bench = Bench()
    begin, budget = time.time(), float(os.environ.get("BENCH_SECONDS", "55"))
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        for k in range(part, 100000, shards):
            if time.time() - begin > budget:
                break
            row = bench.run(k, many)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
