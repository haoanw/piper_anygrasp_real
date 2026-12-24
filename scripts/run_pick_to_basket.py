#!/usr/bin/env python3
"""PiPER 左臂：把黄色木板上的任意物体放进右边竹篮（命令行版，和网页控制台用同一套流程）。

默认 --mode observe 严格只读：不使能电机、不发任何 CAN 控制帧，只拍照、规划、出图。
真机执行需要 --mode execute --arm，并在终端输入 ENABLE 确认。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anygrasp_real import RUNS_DIR  # noqa: E402
from anygrasp_real.cameras import load_snapshot  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.mind import OtherProcess, Ready, SameProcess  # noqa: E402
from anygrasp_real.pipeline import PickPipeline  # noqa: E402
from anygrasp_real.robot_left import OperatorStopped, RobotError, SafeLeftArm  # noqa: E402
from anygrasp_real.segment import SensingError  # noqa: E402
from anygrasp_real.web.camera_stream import LiveCameras  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PiPER 左臂：木板上的任意物体 → 右边竹篮")
    p.add_argument("--mode", choices=("observe", "dry-run", "execute", "park"), default="observe", help="observe 只读规划；dry-run 再列出每段轨迹；execute 真机抓取；park 回原位")
    p.add_argument("--arm", action="store_true", help="execute / park 必须显式加此开关")
    p.add_argument("--prompt", default="", help="用英文指定要抓的物体；留空则木板上的东西都可以抓")
    p.add_argument("--loop", action="store_true", help="一直抓到木板清空（默认抓走一个就停）")
    p.add_argument("--max-attempts", "--max-cycles", type=int, default=30, help="最多抓几次")
    p.add_argument("--speed", type=int, default=50, help="真机速度百分比（15~100，第一次用从 25 或 50 开始）")
    p.add_argument("--step-confirm", action="store_true", help="每次运动前按回车确认")
    p.add_argument("--no-sam", action="store_true", help="不用 SAM，只靠深度找物体（会漏掉很薄的东西）")
    p.add_argument("--snapshot", default="", help="用已有的快照目录离线规划（不打开相机，也不读手臂）")
    p.add_argument("--out-dir", default="", help="诊断文件放到哪个目录")
    return p.parse_args()


class ConfirmEachMove:
    """在每次运动前等一次回车，其余原样交给真正的手臂。"""

    MOVES = {"move": "移动", "approach": "直线伸向抓取点", "spread": "张开手指", "close_on_object": "合爪"}

    def __init__(self, arm: SafeLeftArm) -> None:
        object.__setattr__(self, "arm", arm)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.arm, name, value)

    def __enter__(self) -> "ConfirmEachMove":
        self.arm.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.arm.__exit__(*exc)

    def __getattr__(self, name: str):
        fn = getattr(self.arm, name)
        if name not in self.MOVES:
            return fn

        def asked(*args, **kw):
            input(f"  [单步确认] {self.MOVES[name]} {kw.get('label', '')}，按回车执行 ...")
            return fn(*args, **kw)

        return asked


def main() -> None:
    args = _parse_args()
    moves = args.mode in ("execute", "park")
    if moves and not args.arm:
        raise SystemExit("安全拦截：真机运动必须同时加 --arm。")
    if moves and args.snapshot:
        raise SystemExit("快照只能离线规划，不能用来驱动真机。")

    cfg = load_bench_config()
    base = Path(args.out_dir) if args.out_dir else RUNS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.mode}"
    open_m = float(cfg.safety["gripper_open_m"])

    def new_dir() -> Path:
        base.mkdir(parents=True, exist_ok=True)
        d = base / f"look_{len(list(base.glob('look_*'))) + 1:02d}"
        d.mkdir()
        return d

    def read_pose() -> tuple[np.ndarray, float]:
        if args.snapshot:
            return cfg.left_arm.park.copy(), open_m
        try:
            with SafeLeftArm(cfg.left_arm, moves=False) as arm:
                q, w = arm.read()
            return q, w if np.isfinite(w) else open_m
        except RobotError:
            if moves:
                raise
            print("[警告] 读不到左臂的关节角，按它停在原位来规划，结果只能看看。")
            return cfg.left_arm.park.copy(), open_m

    def open_arm(speed: int):
        arm = SafeLeftArm(cfg.left_arm, moves=True, speed_percent=speed, grip_force_n=float(cfg.safety["grip_force_n"]))
        return ConfirmEachMove(arm) if args.step_confirm else arm

    cameras = None if args.snapshot else LiveCameras(cfg)
    mind = OtherProcess(cfg) if args.mode == "execute" else SameProcess(cfg)          # 真机抓的时候，边走边在另一个进程里算下一个

    def leave(code: int) -> None:
        mind.close()
        if cameras is not None:
            cameras.close()
        sys.exit(code)

    for _ in range(100):
        if cameras is None or not cameras.missing():
            break
        time.sleep(0.1)
    pipe = PickPipeline(
        cfg, snap=(lambda n: Ready(load_snapshot(cfg, Path(args.snapshot)))) if cameras is None else cameras.snap, mind=mind,
        read_pose=read_pose, open_arm=open_arm if moves else None, new_run_dir=new_dir, log=lambda m: print(m, flush=True), save_photos=not args.snapshot,
    )

    if moves:
        print("=" * 72)
        print(f"⚠️  左臂 ({cfg.left_arm.channel}) 马上要动：{'回原位' if args.mode == 'park' else '抓木板上的东西放进右边竹篮'}")
        print(f"   速度 {args.speed}% | 夹持力 {cfg.safety['grip_force_n']}N | 按 Ctrl-C 立即锁停")
        print("=" * 72)
        if input("人离开工作台、手放在 Ctrl-C 上以后，输入 ENABLE 开始：").strip() != "ENABLE":
            print("已取消。")
            leave(0)
    try:
        if args.mode == "park":
            pipe.park(args.speed)
            leave(0)
        if args.mode == "execute":
            res = pipe.run(prompt=args.prompt, use_sam=not args.no_sam, speed_percent=args.speed, max_attempts=args.max_attempts, only_one=not args.loop)
            leave(0 if res.placed and not res.left else 1)
        _, nxt = pipe.preview(prompt=args.prompt, use_sam=not args.no_sam)
        for w in nxt.why.values():
            print(f"没选：{w}")
        if nxt.plan is None:
            print("没有能执行的抓法。")
            leave(1)
        print(f"会抓{nxt.text}。示意图在 {base}")
        if args.mode == "dry-run":
            for name, path, opening in nxt.plan.segments:
                turn = float(np.degrees(np.abs(np.diff(path, axis=0)).sum(0).max())) if len(path) > 1 else 0.0
                print(f"  {name:12s} 转得最多的关节转 {turn:5.1f}°  夹爪 {opening * 1000:3.0f}mm")
        print("规划通过，手臂没有动。真机执行：--mode execute --arm")
        leave(0)
    except OperatorStopped as exc:
        print(f"\n[已停止] {exc}。要继续的话先运行 --mode park --arm 回原位。")
        leave(130)
    except (RobotError, SensingError) as exc:
        print(f"\n[停下了] {exc}")
        leave(2)


if __name__ == "__main__":
    main()
