"""不碰真机，把网页控制台的每个按钮点一遍：相机画面是渲染的，手臂是仿真的，请求走真的 HTTP。

用法：python tools/web_test.py [场景编号]
检查：只读规划不动手臂；执行规划好的抓法；清空木板；搬运途中急停，再回停靠位（手里有东西时不松手，第二次才张开）。
"""

import dataclasses
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import closed_loop_test as C  # noqa: E402
import simkit as K  # noqa: E402

from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.robot_left import OperatorStopped  # noqa: E402
from anygrasp_real.web.server import GraspController, Handler  # noqa: E402


class StoppableArm(K.SimArm):
    """每个控制周期都看一眼停止信号，和真机一样停在原地。"""

    stop_event: threading.Event

    def _walk(self, points, speed) -> None:
        for q in points:
            n = max(1, int(np.ceil(float(np.abs(q - self.q).max()) / 0.03)))
            for a in np.linspace(0.0, 1.0, n + 1)[1:]:
                if self.stop_event.is_set():
                    raise OperatorStopped("收到停止指令，左臂已立即保持在当前位置")
                super()._walk([self.q + (q - self.q) * a], speed)


class FakeCameras:
    def __init__(self, bench: C.Bench, world, arm, rng) -> None:
        self.bench, self.world, self.arm, self.rng = bench, world, arm, rng
        self.wrist_camera = None         # 手腕相机的形状，有了它才把夹爪画进照片

    def capture_views(self, num_depth_frames: int = 7, timeout_s: float = 6.0):
        b = self.bench
        bg = b.bg_arm if np.abs(self.arm.q - b.cfg.left_arm.park).max() < 0.08 else b.bg_clear
        views, masks = K.render_views(b.cfg, bg, self.world.on_board(), b.base, self.rng)
        P.sam_board_masks = lambda *a, m=K.jitter_masks(masks, self.rng), **k: [x for x in m if x.sum() >= 50]
        if self.wrist_camera is not None and min(np.abs(self.arm.q - q).max() for q in (b.cfg.left_arm.park, b.cfg.left_arm.look)) > 0.08:
            K.paint_gripper(views, self.arm._pose(self.arm.q), self.arm.read()[1], self.wrist_camera, self.rng)
        return {n: dataclasses.replace(v, T_left_cam=b.cfg.T_left_board @ v.T_left_cam) for n, v in views.items()}

    def status(self):
        return {c: {"open": True, "serial": "fake", "error": ""} for c in ("cam_high", "cam_low")}

    def latest_jpeg(self, cam: str, overlay_roi: bool = True) -> bytes:
        return cv2.imencode(".jpg", self.bench.bg_clear[f"{cam}_bgr"])[1].tobytes()

    def close(self) -> None:
        pass


class FakeWatcher:
    def __init__(self, arm, park) -> None:
        self.arm, self.park, self.online = arm, park, True

    def current_q_model(self):
        return self.arm.read() if self.online else None

    def snapshot(self):
        q, w = self.arm.read()
        return {"channel": "sim", "seen": self.online, "ctrl_mode": 1, "ctrl_text": "仿真", "arm_status": 0, "status_text": "正常", "teach_status": 0, "err_code": 0,
                "joints_deg": np.degrees(q).round(1).tolist(), "gripper_mm": round(w * 1000, 1), "parked": bool(np.abs(q - self.park).max() < 0.08), "error": ""}

    def close(self) -> None:
        pass


def main() -> None:
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    bench = C.Bench()
    items, world, arm, rng, _ = bench.scene(k, True)
    arm.__class__ = StoppableArm
    watcher = FakeWatcher(arm, bench.cfg.left_arm.park)
    cameras = FakeCameras(bench, world, arm, rng)
    ctrl = GraspController(cameras=cameras, watcher=watcher, open_arm=lambda speed: arm)
    cameras.wrist_camera = ctrl.pipe.checker.camera_body
    arm.stop_event = ctrl._stop_event
    ctrl.pipe.save_photos = False
    Handler.ctrl = ctrl
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    bad: list[str] = []

    def call(path: str, body: dict | None = None) -> tuple[int, dict]:
        req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def wait(until=lambda s: not s["busy"], limit: float = 150.0) -> dict:
        end = time.time() + limit
        while time.time() < end:
            s = call("/api/state")[1]
            if until(s) or not s["busy"]:
                return s
            time.sleep(0.05)
        raise SystemExit("等太久了：" + "\n".join(call("/api/state")[1]["logs"][-8:]))

    def check(what: str, ok: bool) -> None:
        print(("通过  " if ok else "失败  ") + what, flush=True)
        bad.extend([] if ok else [what])

    t0 = time.time()
    with urllib.request.urlopen(base + "/") as r:
        check("网页能打开", "PiPER" in r.read().decode())
    with urllib.request.urlopen(base + "/stream/cam_high?roi=1") as r:
        check("实时画面有图", b"--frame" in r.read(64))
    q0, n0 = arm.q.copy(), len(world.on_board())

    call("/api/plan", {"prompt": "", "use_sam": True})
    s = wait()
    check("只读规划：有计划，手臂没动", s["has_ready_plan"] and np.allclose(arm.q, q0) and s["error"] is None)
    check("网页要显示的数都有", all(k in (s["plan_summary"] or {}) for k in ("grasp_score", "grasp_width_mm", "open_width_mm", "drop_xyz_left_m", "min_obs_clearance_mm")) and s["scene_info"]["basket_found"])
    with urllib.request.urlopen(base + s["overview_url"]) as r:
        check("示意图能打开", r.read(4) == b"\x89PNG")

    code, _ = call("/api/execute", {"prompt": "", "speed": 25})
    busy_code, _ = call("/api/loop", {"speed": 25})
    s = wait()
    check("执行规划好的抓法：抓走一个，回到停靠位", code == 200 and len(world.on_board()) == n0 - 1 and s["arm"]["parked"] and s["cycle_count"] == 1)
    check("忙的时候拒绝别的任务", busy_code == 409)

    call("/api/execute", {"prompt": "", "speed": 25})
    s = wait(lambda s: s["steps"][5]["status"] == "running")
    time.sleep(0.4)
    call("/api/stop", {})
    s = wait()
    held, up = world.touching(), not s["arm"]["parked"]
    check(f"搬运途中急停：停在半空（{'夹着东西' if held else '手里是空的'}）", up and bool(s["error"]))
    code, _ = call("/api/execute", {"prompt": "", "speed": 25})
    s = wait()
    check("没回停靠位之前不让继续抓", "停靠位" in (s["error"] or ""))
    call("/api/park", {"speed": 25})
    s = wait()
    check("急停后回停靠位" + ("，手里的东西没有松" if held else ""), s["arm"]["parked"] and s["error"] is None and world.touching() == held)
    call("/api/park", {"speed": 25})
    s = wait()
    check("再点一次回停靠位，手指张开", s["arm"]["gripper_mm"] > 85)

    if held:                       # 仿真里松手后东西会掉在停靠位旁边，不再计入
        world.sort_out()
    left = len(world.on_board())
    call("/api/loop", {"speed": 25})
    s = wait()
    check(f"清空木板：剩下的 {left} 个，抓完还有 {len(world.on_board())} 个", s["error"] is None and s["arm"]["parked"] and len(world.on_board()) <= max(0, left - 1))

    watcher.online = False
    call("/api/execute", {"prompt": "", "speed": 25})
    s = wait()
    check("读不到关节角时不动手臂", "CAN" in (s["error"] or ""))
    print("\n".join(s["logs"]) if bad or "-v" in sys.argv else "")
    print(f"物体 {[n for n, _, _ in items]}，用时 {time.time() - t0:.0f}s，" + (f"有 {len(bad)} 项没通过" if bad else "全部通过"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
