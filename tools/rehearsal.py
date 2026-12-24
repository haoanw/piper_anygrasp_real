"""彩排：网页、识别进程、相机线程、手臂驱动全用真的代码，只有最底下的相机和 CAN 换成仿真，按真实时间跑。不碰真机，也不占相机。

用法：python tools/rehearsal.py [场景编号] [--kind flow|crowded|many|single] [--port 8799]      打开网页自己点
      python tools/rehearsal.py [场景编号] --auto 100                                         自动按 100% 的速度"全部抓走"，跑完打印结果
      python tools/rehearsal.py [场景编号] --stop 100                                         自动抓，搬运途中急停，看手臂停得怎么样，再回原位
加 --asleep：手臂从断电趴着的姿势开始，电机没上电，关节 2、3 被自重压在限位外面 1.8°。
"""

import argparse
import ctypes
import dataclasses
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import closed_loop_test as C  # noqa: E402
import simkit as K  # noqa: E402

from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402

if __name__ == "__mp_main__" and "REHEARSAL_OUTLINES" in os.environ:       # 识别进程里：不占显卡，SAM 的轮廓用渲染时的真实轮廓代替
    P.sam_outlines = lambda *_, **__: K.outlines(list(np.load(os.environ["REHEARSAL_OUTLINES"])))
ASLEEP = np.radians([-0.03, -1.83, 1.79, -3.84, 22.02, 22.09])             # 真机断电趴着时的关节角（2026-12-24 05:32 量的）
TICK_S, CAMS, H, W, MOST = 0.02, ("cam_high", "cam_low"), 480, 640, 12


class Wire:
    """三个进程共用的一块内存：控制台发来的指令、手臂现在的样子、最新的画面。"""

    def __init__(self, ctx) -> None:
        self._order = ctx.RawArray(ctypes.c_double, 7)                       # 关节目标 6 个，手指目标
        self._now = ctx.RawArray(ctypes.c_double, 9 + 17 * MOST)             # 时刻、关节 6 个、手指、最多晚了多久、每个物体在不在木板上和位姿
        self._film = ctx.RawArray(ctypes.c_uint8, len(CAMS) * H * W * 5)
        self._stamp = ctx.RawArray(ctypes.c_double, 1)
        self.lock, self.film_lock = ctx.Lock(), ctx.Lock()

    def view(self, name: str, kind=np.float64) -> np.ndarray:
        return np.frombuffer(getattr(self, name), dtype=kind)

    def order(self, q: np.ndarray | None = None, grip: float | None = None) -> np.ndarray:
        with self.lock:
            a = self.view("_order")
            if q is not None:
                a[:6] = q
            if grip is not None:
                a[6] = grip
            return a.copy()

    def now(self) -> np.ndarray:
        with self.lock:
            return self.view("_now").copy()


def _scene(k: int, kind: str):
    bench = C.Bench()
    items, world, arm, rng, _ = bench.scene(k, kind)
    return bench, items, world, arm, rng


def run_arm(wire: Wire, k: int, kind: str) -> None:
    """仿真的手臂和物体，按真实时间走。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _, _, world, arm, _ = _scene(k, kind)
    due, late, parent = time.monotonic(), 0.0, os.getppid()
    arm.q = arm.q_seen = wire.order()[:6]
    arm._sent = [arm.q.copy()] * len(arm._sent)
    while os.getppid() == parent:
        o = wire.order()
        arm._grip_target_m = float(o[6])
        q, w = arm._tick(o[:6])
        with wire.lock:
            a = wire.view("_now")
            a[0], a[1:7], a[7], a[8] = time.time(), q, w, late
            for j, where in enumerate(world.where):
                a[9 + 17 * j], a[10 + 17 * j : 26 + 17 * j] = ("board", "basket", "lost").index(where) + 1.0 if where in ("board", "basket") else 3.0, world.pose(j).ravel()
        due = max(due + TICK_S, time.monotonic() - 0.1)
        late = max(late, time.monotonic() - due)
        time.sleep(max(0.0, due - time.monotonic()))


def run_cameras(wire: Wire, k: int, kind: str) -> None:
    """仿真的相机。画一张要零点几秒；什么都没动的时候，画好的那张一直算最新的，和真相机一样每秒能给 30 帧。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    bench, _, world, arm, rng = _scene(k, kind)
    parts, where, masks_file = [], [], os.environ["REHEARSAL_OUTLINES"]
    camera = C.Photographer(bench, NS(on_board=lambda: parts, where=where), arm, rng, CollisionChecker(bench.cfg, arm.kin))
    drawn, parent = None, os.getppid()
    while os.getppid() == parent:
        a = wire.now()
        if a[0] == 0.0:
            time.sleep(0.01)
            continue
        if drawn is not None and float(np.abs(a[1:8] - drawn[1:8]).max()) < 1e-3 and float(np.abs(a[9:] - drawn[9:]).max()) < 1e-3:
            wire.view("_stamp")[0] = a[0] * 1000.0
            time.sleep(0.004)
            continue
        q, w = a[1:7].copy(), float(a[7])
        camera.arm = NS(q=q, err=arm.err, _pose=arm._pose, read=lambda now=(q, w): now)
        parts[:] = [(world.parts[j], a[10 + 17 * j : 26 + 17 * j].reshape(4, 4)) for j in range(len(world.parts)) if a[9 + 17 * j] == 1.0]
        where[:] = ["board"] * len(parts)
        views = camera()
        with open(masks_file + ".new", "wb") as f:
            np.save(f, np.array(K.jitter_masks(list(camera.masks.values()), rng), bool).reshape(-1, H, W))
        os.replace(masks_file + ".new", masks_file)
        with wire.film_lock:
            film = wire.view("_film", np.uint8).reshape(len(CAMS), -1)
            for c, n in enumerate(CAMS):
                film[c, : H * W * 2] = np.nan_to_num(np.round(views[n].depth_m * 1000.0)).astype(np.uint16).view(np.uint8).ravel()
                film[c, H * W * 2 :] = views[n].rgb_bgr.ravel()
            wire.view("_stamp")[0] = a[0] * 1000.0
        drawn = a


class Table:
    """控制台这一边：给指令、读状态、取画面。"""

    def __init__(self, k: int, kind: str, asleep: bool = False) -> None:
        bench, self.items, self.world, self.arm, _ = _scene(k, kind)
        self.rig, self.base = bench.cfg.left_arm, bench.base
        cameras = {n: {a: b for a, b in c.items() if a != "lens"} if isinstance(c, dict) else c for n, c in bench.cfg.cameras.items()}       # 渲染的画面没有镜头畸变
        self.cfg = dataclasses.replace(bench.cfg, left_arm=dataclasses.replace(self.rig, channel=f"sim{os.getpid()}"), cameras=cameras)
        os.environ["REHEARSAL_OUTLINES"] = f"/dev/shm/rehearsal_{os.getpid()}.npy"
        ctx = multiprocessing.get_context("spawn")
        self.wire, self.speed_percent, self.powered, self.goal = Wire(ctx), 0, not asleep, None
        self.wire.order(ASLEEP if asleep else self.arm.q, 0.068 if asleep else 0.095)
        self.jobs = [ctx.Process(target=job, args=(self.wire, k, kind), daemon=True) for job in (run_arm, run_cameras)]
        for p in self.jobs:
            p.start()
        while self.wire.view("_stamp")[0] == 0.0:
            time.sleep(0.05)
        self.sent: list[tuple[float, np.ndarray]] = []              # 每次发来的关节目标
        self.refused = 0                                            # 有几个目标超出限位
        self.track: list[np.ndarray] = []                           # 手臂实际怎么走的
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while True:
            self.track.append(self.wire.now()[:8])
            time.sleep(0.01)

    @property
    def q(self) -> np.ndarray:
        return self.wire.now()[1:7]

    @property
    def w(self) -> float:
        return float(self.wire.now()[7])

    def where(self) -> list[str]:
        a = self.wire.now()
        return [("board", "basket", "lost")[int(a[9 + 17 * j]) - 1] for j in range(len(self.items))]

    def command(self, q: np.ndarray) -> None:
        """关节目标。超出限位的，固件不理；电机没上电的时候只记着，上电以后才动。"""
        lo, hi = self.rig.joint_limits.T
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            self.refused += 1
            return
        self.sent.append((time.monotonic(), q))
        self.goal = q
        if self.powered:
            self.wire.order(q)

    def power_on(self) -> bool:
        if not self.powered:
            self.powered = True
            if self.goal is not None:
                self.wire.order(self.goal)
        return True

    def next_frame(self, cam: str, last_ms: float) -> tuple[float, np.ndarray, np.ndarray]:
        """这台相机的下一帧：曝光时刻（毫秒）、深度、彩色。"""
        end = time.monotonic() + 3.0
        while True:
            time.sleep(max(0.002, last_ms / 1000.0 + 1 / 30 - time.time()))
            at = float(self.wire.view("_stamp")[0])
            if at > last_ms + 1.0:
                with self.wire.film_lock:
                    film = self.wire.view("_film", np.uint8).reshape(len(CAMS), -1)[CAMS.index(cam)].copy()
                    at = float(self.wire.view("_stamp")[0])
                return at, film[: H * W * 2].view(np.uint16).reshape(H, W), film[H * W * 2 :].reshape(H, W, 3)
            if time.monotonic() > end:
                raise RuntimeError("仿真相机没有出图")


def install(table: Table) -> None:
    """把相机库、CAN 库、PiPER 的库换成仿真的。"""
    rig = table.rig

    # ---- pyrealsense2 ----
    class Frame:
        def __init__(self, data: np.ndarray, at: float) -> None:
            self.data, self.at = data, at

        def get_data(self) -> np.ndarray:
            return self.data

        def get_timestamp(self) -> float:
            return self.at

        def get_frame_timestamp_domain(self) -> str:
            return "global"

    class Pipeline:
        def start(self, cfg):
            self.cam = next(n for n in table.base if table.cfg.cam_serial(n) == cfg.serial)
            self.last, v = 0.0, table.base[self.cam]
            lens = NS(as_video_stream_profile=lambda: NS(get_intrinsics=lambda: NS(fx=v.fx, fy=v.fy, ppx=v.cx, ppy=v.cy)))
            return NS(get_stream=lambda _: lens, get_device=lambda: NS(first_depth_sensor=lambda: NS(get_depth_scale=lambda: 0.001)))

        def wait_for_frames(self, _ms):
            self.last, depth, color = table.next_frame(self.cam, self.last)
            return NS(get_depth_frame=lambda at=self.last: Frame(depth, at), get_color_frame=lambda at=self.last: Frame(color, at))

        def stop(self) -> None:
            pass

    class Config:
        serial = ""

        def enable_device(self, serial: str) -> None:
            self.serial = serial

        def enable_stream(self, *_) -> None:
            pass

    rs = types.ModuleType("pyrealsense2")
    rs.pipeline, rs.config, rs.align = Pipeline, Config, lambda _: NS(process=lambda f: f)
    rs.stream, rs.format, rs.timestamp_domain = NS(color=1, depth=2), NS(bgr8=1, z16=2), NS(global_time="global")

    # ---- can（只用来听关节角） ----
    class Bus:
        def __init__(self, **_) -> None:
            self.n = 0

        def recv(self, timeout: float = 0.0):
            time.sleep(0.004)
            self.n += 1
            mdeg, um = np.round(np.degrees(rig.model_to_raw(table.q)) * 1000).astype(int), round(table.w * 1e6)
            pair = lambda i: b"".join(int(v).to_bytes(4, "big", signed=True) for v in mdeg[i : i + 2])  # noqa: E731
            data = (bytes([int(table.powered), 0, 0, 0, 0, 0, 0, 0]), pair(0), pair(2), pair(4), int(um).to_bytes(4, "big", signed=True) + bytes(4))
            i = self.n % 5
            return NS(arbitration_id=(0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8)[i], data=data[i])

        def shutdown(self) -> None:
            pass

    can = types.ModuleType("can")
    can.interface = NS(Bus=Bus)

    # ---- pyAgxArm ----
    say = lambda **kw: NS(msg=NS(**kw), timestamp=time.time())  # noqa: E731

    class Gripper:
        def get_gripper_status(self):
            return say(value=table.w, mode="width", force=0.0, foc_status=NS(driver_enable_status=True))

        def get_gripper_teaching_pendant_param(self):
            return say(max_range_config=0.1)

        def move_gripper_m(self, value: float, force: float) -> None:
            table.wire.order(grip=float(value))

    class Robot:
        OPTIONS = NS(EFFECTOR=NS(AGX_GRIPPER="agx"))

        def init_effector(self, _):
            return Gripper()

        def get_joint_angles(self):
            return NS(msg=[float(v) for v in rig.model_to_raw(table.q)], timestamp=time.time())

        def get_leader_joint_angles(self):
            return None

        def get_arm_status(self):
            return say(arm_status=0, ctrl_mode=int(table.powered), teach_status=0)

        def get_firmware(self):
            return {"software_version": "S-V1.8-8"}

        def move_j(self, q: list[float]) -> None:
            table.command(rig.raw_to_model(np.array(q)))

        def set_speed_percent(self, percent: int) -> None:
            table.speed_percent = percent

        connect = disconnect = set_motion_mode = lambda self, *_: None
        enable = lambda self: table.power_on()  # noqa: E731

    agx = types.ModuleType("pyAgxArm")
    agx.AgxArmFactory = NS(create_arm=lambda _cfg: Robot())
    agx.ArmModel = NS(PIPER="piper")
    agx.create_agx_arm_config = lambda **kw: kw
    agx.resolve_firmware_profile = lambda *_: "v188"
    sys.modules.update({"pyrealsense2": rs, "can": can, "pyAgxArm": agx})


def drive(table: Table, port: int, speed: int, stop: bool) -> None:
    """像人一样通过网页接口操作一遍，把结果打印出来。"""
    base = f"http://127.0.0.1:{port}"

    def call(path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read())

    seen: list[str] = []

    def wait(until=lambda s: False, limit: float = 70.0) -> dict:
        end = time.time() + limit
        while True:
            s = call("/api/state")
            for line in s["logs"][len(seen):]:
                seen.append(line)
                print(line, flush=True)
            if until(s) or not s["busy"]:
                return s
            if time.time() > end:                       # 看够了：停下来
                print("到时间了，停", flush=True)
                call("/api/stop", {})
                end = 1e18
            time.sleep(0.05)

    while True:
        time.sleep(0.2)
        try:
            s = call("/api/state")
        except OSError:
            continue
        if all(c["open"] for c in s["cameras"].values()) and s["arm"]["seen"]:
            break
    t0 = time.time()
    call("/api/run", {"speed": speed, "picks": [], "look": ""})
    if stop:
        s = wait(lambda s: any(x["key"] == "lift" and x["status"] == "running" for x in s["steps"]))
        time.sleep(0.8)
        n = len(table.track)
        call("/api/stop", {})
        s = wait()
        time.sleep(1.0)
        t, q = np.array(table.track[n - 12 :])[:, 0], np.array(table.track[n - 12 :])[:, 1:7]
        new = np.r_[True, np.diff(t) > 0]
        t, q = t[new], q[new]
        v, j = np.abs(np.diff(q, axis=0)).max(1) / np.diff(t), int(np.argmax(np.abs(q[4] - q[0])))
        way, still = np.sign(q[4, j] - q[0, j]), t[1:][v > 0.02]
        print(f"急停：当时最快的关节 {v[:4].max():.2f} rad/s，{(still[-1] if len(still) else t[4]) - t[4]:.2f} 秒后完全停住，多走 {np.degrees(np.abs(q - q[4]).max()):.1f}°，往回弹 {np.degrees((way * q[4:, j]).max() - way * q[-1, j]):.1f}°")
        print("提示：", s["error"], "|", s["logs"][-1])
        call("/api/park", {"speed": 25})
        s = wait()
        print("回原位：", s["error"], s["logs"][-2:], "手指", round(table.w * 1000), "mm")
    else:
        s = wait()
    at, q = np.array([r[0] for r in table.sent]), np.array([r[1] for r in table.sent])
    gap, step = np.diff(at), np.abs(np.diff(q, axis=0)).max(1)
    busy = step > 1e-6
    print(json.dumps({"seconds": round(time.time() - t0, 1), "where": table.where(), "error": s["error"], "run": s["run"], "largest_step_deg": round(float(np.degrees(step.max())), 2),
                      "command_gap_ms": {"median": round(float(np.median(gap[busy])) * 1000, 1), "99%": round(float(np.percentile(gap[busy], 99)) * 1000, 1), "max": round(float(gap[busy].max()) * 1000, 1)},
                      "refused_targets": table.refused, "sim_late_s": round(float(table.wire.now()[8]), 3), "firmware_speed": table.speed_percent}, ensure_ascii=False), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scene", nargs="?", type=int, default=0)
    p.add_argument("--kind", default="flow")
    p.add_argument("--port", type=int, default=8799)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--auto", type=int, default=0)
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--asleep", action="store_true")
    args = p.parse_args()
    table = Table(args.scene, args.kind, args.asleep)
    install(table)
    from anygrasp_real.web import server

    server.load_bench_config = lambda *_, **__: table.cfg
    sys.argv = [sys.argv[0], "--host", args.host, "--port", str(args.port)]
    if args.auto or args.stop:
        def go() -> None:
            try:
                drive(table, args.port, args.auto or args.stop, bool(args.stop))
            finally:
                os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=go, daemon=True).start()
    try:
        server.main()
    finally:
        for job in table.jobs:
            job.terminate()
        Path(os.environ["REHEARSAL_OUTLINES"]).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
