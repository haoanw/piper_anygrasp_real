"""PiPER 左臂任意物体抓取 Web 控制台服务端（默认端口 8792，零第三方 Web 框架依赖）。"""

from __future__ import annotations

import argparse
import collections
import json
import signal
import threading
import time
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, ContextManager

import numpy as np

from .. import RUNS_DIR
from ..config import load_bench_config
from ..pipeline import Arm, Look, PickPipeline
from ..planner import PlannedPickAndPlace
from ..robot_left import OperatorStopped, RobotError, SafeLeftArm
from ..segment import SensingError
from .arm_watcher import LeftArmWatcher
from .camera_stream import LiveCameras

HTML_PATH = Path(__file__).with_name("index.html")
PLAN_VALID_S = 180.0        # 规划好的计划放久了就不能直接执行：东西可能被动过

STEPS_TEMPLATE = [
    ("capture", "双目拍照"),
    ("perceive", "找物体和竹篮"),
    ("grasp", "选抓法"),
    ("plan", "规划避障路线"),
    ("approach", "接近并夹住"),
    ("lift", "抬起、搬运"),
    ("drop", "放进竹篮"),
    ("park", "回到出发位置"),
]


class GraspController:
    """网页和抓取流程之间的一层：保证同时只跑一个任务，把进度、计划、日志交给网页。抓取本身都在 PickPipeline 里。"""

    def __init__(self, *, cameras: Any = None, watcher: Any = None, open_arm: Callable[[int], ContextManager[Arm]] | None = None) -> None:
        self.cfg = load_bench_config()
        self.cameras = cameras if cameras is not None else LiveCameras(self.cfg)
        self.watcher = watcher if watcher is not None else LeftArmWatcher(self.cfg.left_arm)

        self._lock = threading.Lock()
        self._busy = False
        self._mode = "idle"  # idle | planning | executing | looping | parking
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._steps: list[dict[str, str]] = [{"key": k, "name": n, "status": "idle"} for k, n in STEPS_TEMPLATE]
        self._logs: collections.deque[str] = collections.deque(maxlen=240)
        self._last_error: str | None = None
        self._ready: tuple[Look, PlannedPickAndPlace, str, float] | None = None      # 等着执行的计划：(照片, 计划, 指定的物体, 规划时间)
        self._last_plan_summary: dict[str, Any] | None = None
        self._last_scene_info: dict[str, Any] | None = None
        self._last_overview: Path | None = None
        self._last_overview_ts: float = 0.0
        self._last_run_id: str = ""
        self._cycle_count: int = 0
        self.pipe = PickPipeline(
            self.cfg,
            capture=lambda: self.cameras.capture_views(num_depth_frames=7, timeout_s=6.0),
            read_pose=self._current_pose,
            open_arm=open_arm or self._open_arm,
            new_run_dir=self._new_run_dir,
            log=self._log,
            step=self._set_step,
            publish=self._publish,
            stopped=self._stop_event.is_set,
        )
        self._log("系统已就绪。建议先点「观测并规划（只读）」，看看找到的物体和选的抓法对不对。")

    def close(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(3.0)
        self.watcher.close()
        self.cameras.close()

    # ---- 抓取流程要用的东西 ----
    def _open_arm(self, speed_percent: int) -> SafeLeftArm:
        return SafeLeftArm(
            self.cfg.left_arm, moves=True, speed_percent=speed_percent, grip_force_n=float(self.cfg.safety["grip_force_n"]), stop_event=self._stop_event
        )

    def _current_pose(self) -> tuple[np.ndarray, float]:
        got = self.watcher.current_q_model()
        if got is not None:
            return got
        if self._mode != "planning":
            raise RobotError("读不到左臂的关节角（CAN 没有反馈），不能动。请检查左臂电源和 CAN 连接")
        self._log("警告：读不到左臂的关节角，按它停在停靠位来规划，结果只能看看，不能执行。")
        return self.cfg.left_arm.park.copy(), float(self.cfg.safety["gripper_open_m"])

    @staticmethod
    def _new_run_dir() -> Path:
        while True:
            d = RUNS_DIR / time.strftime("web_%Y%m%d_%H%M%S")
            if not d.exists():
                d.mkdir(parents=True)
                return d
            time.sleep(0.2)

    def _publish(self, **info: Any) -> None:
        with self._lock:
            if "scene_info" in info:
                self._last_scene_info, self._last_plan_summary = info["scene_info"], None
            if "run_id" in info:
                self._last_run_id = info["run_id"]
            if "plan_summary" in info:
                self._last_plan_summary = info["plan_summary"]
            if "overview" in info:
                self._last_overview, self._last_overview_ts = info["overview"], time.time()
            if "placed" in info:
                self._cycle_count += 1

    def _log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self._lock:
            self._logs.append(line)

    def _reset_steps(self) -> None:
        with self._lock:
            for s in self._steps:
                s["status"] = "idle"

    def _set_step(self, key: str, status: str) -> None:
        if key == "capture" and status == "running":        # 每次重新拍照就是新的一轮
            self._reset_steps()
        with self._lock:
            for s in self._steps:
                if s["key"] == key:
                    s["status"] = status

    # ---- 给网页看的状态 ----
    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "busy": self._busy,
                "mode": self._mode,
                "stopping": self._stop_event.is_set() and self._busy,
                "cameras": self.cameras.status(),
                "arm": self.watcher.snapshot(),
                "steps": [dict(s) for s in self._steps],
                "has_ready_plan": self._ready is not None and time.monotonic() - self._ready[3] < PLAN_VALID_S,
                "plan_summary": self._last_plan_summary,
                "scene_info": self._last_scene_info,
                "overview_url": f"/api/overview?t={int(self._last_overview_ts * 1000)}" if self._last_overview else None,
                "run_id": self._last_run_id,
                "cycle_count": self._cycle_count,
                "error": self._last_error,
                "logs": list(self._logs)[-120:],
                "history": self._list_history(),
            }

    def _list_history(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        if not RUNS_DIR.exists():
            return out
        for p in sorted(RUNS_DIR.glob("web_*/overview.png"), key=lambda x: -x.stat().st_mtime)[:20]:
            rid = p.parent.name
            out.append({"id": rid, "url": f"/api/runs/{rid}/overview.png"})
        return out

    def overview_path(self, run_id: str | None = None) -> Path | None:
        if run_id:
            clean = Path(run_id).name
            cand = RUNS_DIR / clean / "overview.png"
            return cand if cand.exists() else None
        with self._lock:
            return self._last_overview if (self._last_overview and self._last_overview.exists()) else None

    # ---- 任务 ----
    def stop(self) -> None:
        self._stop_event.set()
        self._log("🛑 收到急停/停止指令！正在立即中断任务并锁定左臂当前位置...")

    def _start_job(self, mode: str, target: Callable[[], None]) -> tuple[bool, str]:
        with self._lock:
            if self._busy:
                return False, f"当前正在执行 [{self._mode}]，请先等待完成或点击急停。"
            self._busy = True
            self._mode = mode
            self._last_error = None
            self._stop_event.clear()

        def _runner() -> None:
            error = None
            try:
                target()
            except OperatorStopped as exc:
                error = str(exc)
                self._log(f"🛑 已安全停止：{exc}。要继续的话先点「回停靠位」。")
            except SensingError as exc:
                error = str(exc)
                self._log(f"⚠️ 照片不可靠：{exc}")
            except RobotError as exc:
                error = str(exc)
                self._log(f"⚠️ 左臂停下了：{exc}")
            except Exception as exc:
                error = str(exc)
                self._log(f"❌ 运行出错：{exc}")
                traceback.print_exc()
            finally:
                with self._lock:
                    self._last_error = error
                    self._busy = False
                    self._mode = "idle"

        self._worker = threading.Thread(target=_runner, name=f"job-{mode}", daemon=True)
        self._worker.start()
        return True, "ok"

    def start_plan(self, prompt: str, use_sam: bool) -> tuple[bool, str]:
        """只拍照、识别、规划，不动手臂。"""
        def job() -> None:
            self._ready = None
            look = self.pipe.look(prompt, use_sam)
            plan, why = self.pipe.choose(look, prompt=prompt)
            for w in why:
                self._log(f"没选：{w}")
            if plan is None:
                self._log("木板上没有能抓的物体。" if not why else "这些物体都抓不了，原因见上。")
            elif self.watcher.current_q_model() is not None:
                self._ready = (look, plan, prompt, time.monotonic())
                self._log("✅ 规划通过。看过右侧的图没问题，就可以点「执行」。")

        return self._start_job("planning", job)

    def start_execute(self, prompt: str, use_sam: bool, speed: int, replan: bool = False) -> tuple[bool, str]:
        """抓走一个物体。规划好的计划还新鲜就直接用它，否则重新拍照。没抓到会换抓法再试，最多三次。"""
        def job() -> None:
            ready, self._ready = self._ready, None
            first = None
            if ready is not None and not replan and ready[2] == prompt:
                if time.monotonic() - ready[3] < PLAN_VALID_S:
                    first = ready[:2]
                else:
                    self._log("上次的规划放太久了，重新拍照。")
            self.pipe.run(prompt=prompt, use_sam=use_sam, speed_percent=speed, only_one=True, first=first)

        return self._start_job("executing", job)

    def start_loop(self, prompt: str, use_sam: bool, speed: int, max_cycles: int = 30) -> tuple[bool, str]:
        def job() -> None:
            self._ready = None
            self._log(f"🔁 开始清空木板（最多抓 {max_cycles} 次，速度 {speed}%）。")
            self.pipe.run(prompt=prompt, use_sam=use_sam, speed_percent=speed, max_attempts=max_cycles)

        return self._start_job("looping", job)

    def start_park(self, speed: int) -> tuple[bool, str]:
        def job() -> None:
            self._ready = None
            self._reset_steps()
            self._set_step("park", "running")
            self._log(f"左臂回停靠位（速度 {speed}%）...")
            self.pipe.park(speed)
            self._set_step("park", "done")
            self._log("✅ 左臂已回到停靠位。")

        return self._start_job("parking", job)


class Handler(BaseHTTPRequestHandler):
    ctrl: GraspController

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_bytes(self, data: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, code: int = 200) -> None:
        self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 65536))
        return json.loads(raw.decode("utf-8"))

    def _stream_mjpeg(self, cam: str, overlay: bool) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        try:
            while True:
                jpg = self.ctrl.cameras.latest_jpeg(cam, overlay_roi=overlay)
                if jpg is not None and jpg is not last:
                    last = jpg
                    part = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.write(part)
                    self.wfile.flush()
                time.sleep(0.08)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        path = parsed.path

        if path == "/":
            self._send_bytes(HTML_PATH.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send_json(self.ctrl.state())
        elif path in ("/stream/cam_high", "/stream/cam_low"):
            cam = path.rsplit("/", 1)[-1]
            overlay = qs.get("roi", ["1"])[0] != "0"
            self._stream_mjpeg(cam, overlay)
        elif path == "/api/overview":
            p = self.ctrl.overview_path()
            if p is None:
                self._send_json({"error": "no overview yet"}, 404)
            else:
                self._send_bytes(p.read_bytes(), "image/png")
        elif path.startswith("/api/runs/") and path.endswith("/overview.png"):
            rid = path.split("/")[3]
            p = self.ctrl.overview_path(rid)
            if p is None:
                self._send_json({"error": "not found"}, 404)
            else:
                self._send_bytes(p.read_bytes(), "image/png")
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        body = self._read_json()
        prompt = str(body.get("prompt", "") or "").strip()
        use_sam = bool(body.get("use_sam", True))
        speed = int(np.clip(int(body.get("speed", 25)), 15, 50))

        if path == "/api/stop":
            self.ctrl.stop()
            self._send_json({"ok": True})
        elif path == "/api/plan":
            ok, msg = self.ctrl.start_plan(prompt, use_sam)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/execute":
            replan = bool(body.get("replan", False))
            ok, msg = self.ctrl.start_execute(prompt, use_sam, speed, replan=replan)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/loop":
            max_cycles = int(body.get("max_cycles", 30))
            ok, msg = self.ctrl.start_loop(prompt, use_sam, speed, max_cycles=max_cycles)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/park":
            ok, msg = self.ctrl.start_park(speed)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        else:
            self._send_json({"error": "unknown endpoint"}, 404)


def main() -> None:
    parser = argparse.ArgumentParser(description="PiPER 左臂任意物体抓取 Web 控制台")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8792)
    args = parser.parse_args()

    ctrl = GraspController()
    Handler.ctrl = ctrl
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    def _shutdown(*_) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"PiPER AnyGrasp Web 控制台已启动：http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        ctrl.close()


if __name__ == "__main__":
    main()
