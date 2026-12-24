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
from ..brain import Stage
from ..config import load_bench_config
from ..mind import OtherProcess
from ..pipeline import Arm, PickPipeline
from ..robot_left import OperatorStopped, RobotError, SafeLeftArm
from ..segment import SensingError
from .arm_watcher import LeftArmWatcher
from .camera_stream import LiveCameras

HTML_PATH = Path(__file__).with_name("index.html")
SPEEDS = (25, 50, 75, 100)  # 网页上能选的速度（百分比）

STEPS_TEMPLATE = [
    ("capture", "双目拍照"),
    ("perceive", "找物体和竹篮"),
    ("grasp", "选抓法"),
    ("plan", "规划避障路线"),
    ("approach", "接近并夹住"),
    ("lift", "抬起、搬运"),
    ("drop", "放进竹篮"),
    ("park", "转回拍照位"),
]


class GraspController:
    """网页和抓取流程之间的一层：保证同时只跑一个任务，把进度、计划、日志交给网页。抓取本身都在 PickPipeline 里。"""

    def __init__(self, *, cameras: Any = None, watcher: Any = None, open_arm: Callable[[int], ContextManager[Arm]] | None = None, mind: Any = None) -> None:
        self.cfg = load_bench_config()
        self.mind = mind if mind is not None else OtherProcess(self.cfg)         # 看和想在另一个进程里，一启动就开始热身
        self.cameras = cameras if cameras is not None else LiveCameras(self.cfg)
        self.watcher = watcher if watcher is not None else LeftArmWatcher(self.cfg.left_arm)
        self.speeds = [v for v in SPEEDS if v <= int(self.cfg.safety["max_speed_percent"])]

        self._lock = threading.Lock()
        self._busy = False
        self._mode = "idle"  # idle | planning | executing | looping | parking
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._steps: list[dict[str, str]] = [{"key": k, "name": n, "status": "idle"} for k, n in STEPS_TEMPLATE]
        self._logs: collections.deque[str] = collections.deque(maxlen=240)
        self._last_error: str | None = None
        self._stage: Stage | None = None                  # 最近一次认出来的东西
        self._look_id = ""                                # 它是哪张照片
        self._marks: dict[int, dict[str, Any]] = {}       # 从那以后，每个物体的状态变成了什么
        self._picks: list[int] | None = None              # 还要抓哪几个，按顺序
        self._goal = 0
        self._run: dict[str, Any] = {"placed": 0, "seconds": 0.0}
        self._last_plan_summary: dict[str, Any] | None = None
        self._last_overview: Path | None = None
        self._last_run_id: str = ""
        self._cycle_count: int = 0
        self._history: tuple[float, list[dict[str, str]]] = (-1e9, [])
        self.pipe = PickPipeline(
            self.cfg,
            snap=self.cameras.snap,
            mind=self.mind,
            read_pose=self._current_pose,
            open_arm=open_arm or self._open_arm,
            new_run_dir=self._new_run_dir,
            log=self._log,
            step=self._set_step,
            publish=self._publish,
            stopped=self._stop_event.is_set,
        )
        self._log("系统已就绪。先点「重新看一眼」，找出木板上的东西。")

    def close(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(3.0)
        self.watcher.close()
        self.cameras.close()
        self.mind.close()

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
        self._log("警告：读不到左臂的关节角，按它停在原位来看，结果只能参考。")
        return self.cfg.left_arm.park.copy(), float(self.cfg.safety["gripper_open_m"])

    @staticmethod
    def _new_run_dir() -> Path:
        """用时间起名字；同一秒里有好几个，就在后面加 _2、_3。"""
        name = time.strftime("web_%Y%m%d_%H%M%S")
        for n in range(1, 1000):
            d = RUNS_DIR / (name if n == 1 else f"{name}_{n}")
            try:
                d.mkdir(parents=True)
                return d
            except FileExistsError:
                continue
        raise RuntimeError("runs 目录里同名的太多了")

    def _publish(self, **info: Any) -> None:
        with self._lock:
            if "stage" in info:
                self._stage, self._look_id, self._marks, self._last_plan_summary = info["stage"], info.get("run_id", ""), {}, None
            if "run_id" in info:
                self._last_run_id = info["run_id"]
            for number, text in (info.get("why") or {}).items():
                self._marks[number] = {"state": "cant", "why": text}
            if "now" in info:
                self._marks[info["now"]] = {"state": "now"}
            if info.get("done") is not None:
                self._marks[info["done"]] = {"state": "done"}
            if "picks" in info:
                self._picks = list(info["picks"]) if info["picks"] is not None else None
            if "goal" in info:
                self._goal = info["goal"]
            if "placed" in info:
                self._cycle_count += info["placed"] - self._run["placed"]
                self._run["placed"] = info["placed"]
            if "seconds" in info:
                self._run["seconds"] = round(info["seconds"], 2)
            if info.get("plan_summary") is not None:
                self._last_plan_summary = info["plan_summary"]
            if "overview" in info:
                self._last_overview = info["overview"]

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
        with self._lock:
            order = [s["key"] for s in self._steps]
            for s in self._steps:
                if s["key"] == key:
                    s["status"] = status
                elif status == "running" and order.index(s["key"]) > order.index(key):       # 又从前面的步骤开始了：后面的都还没做
                    s["status"] = "idle"

    # ---- 给网页看的状态 ----
    def state(self) -> dict[str, Any]:
        history, shown = self._list_history(), self.overview_path()
        with self._lock:
            stage = self._stage
            objects = [{**o, **self._marks.get(o["id"], {})} for o in stage.objects] if stage is not None else []
            for o in objects:                          # 不在抓的时候，没有"正在抓"的物体
                if o["state"] == "now" and not self._busy:
                    o["state"] = "free"
            return {
                "busy": self._busy,
                "mode": self._mode,
                "stopping": self._stop_event.is_set() and self._busy,
                "cameras": self.cameras.status(),
                "arm": self.watcher.snapshot(),
                "steps": [dict(s) for s in self._steps],
                "stage": {"look": self._look_id, "objects": objects} if stage is not None else {"look": "", "objects": None},
                "picks": self._picks,
                "goal": self._goal,
                "run": dict(self._run),
                "speeds": self.speeds,
                "plan_summary": self._last_plan_summary,
                "scene_info": stage.info if stage is not None else None,
                "overview_url": f"/api/overview?t={int(shown.stat().st_mtime * 1000)}" if shown is not None else None,
                "run_id": self._last_run_id,
                "cycle_count": self._cycle_count,
                "error": self._last_error,
                "logs": list(self._logs)[-120:],
                "history": history,
            }

    def _list_history(self) -> list[dict[str, str]]:
        """最近 20 次抓取的示意图。翻一遍目录不算快，最多两秒翻一次。"""
        now = time.monotonic()
        if now - self._history[0] > 2.0:
            found = []
            for p in RUNS_DIR.glob("web_*/overview.png") if RUNS_DIR.exists() else ():
                try:
                    found.append((p.stat().st_mtime, p.parent.name))
                except OSError:
                    continue
            self._history = now, [{"id": rid, "url": f"/api/runs/{rid}/overview.png"} for _, rid in sorted(found, reverse=True)[:20]]
        return self._history[1]

    def overview_path(self, run_id: str | None = None) -> Path | None:
        if run_id:
            cand = RUNS_DIR / Path(run_id).name / "overview.png"
        else:
            with self._lock:
                cand = self._last_overview
        return cand if cand is not None and cand.exists() else None

    # ---- 任务 ----
    def stop(self) -> None:
        self._stop_event.set()
        self._log("🛑 收到急停！左臂停在当前位置。")

    def _start_job(self, mode: str, target: Callable[[], None]) -> tuple[bool, str]:
        with self._lock:
            if self._busy:
                return False, "左臂正在忙，等它做完，或者先点急停。"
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
                self._log(f"🛑 已安全停止：{exc}。要继续的话先点「左臂回原位」。")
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
                    self._picks = None

        self._worker = threading.Thread(target=_runner, name=f"job-{mode}", daemon=True)
        self._worker.start()
        return True, "ok"

    def _begin(self) -> None:
        self._reset_steps()
        with self._lock:
            self._run = {"placed": 0, "seconds": 0.0}

    def start_plan(self, prompt: str, use_sam: bool) -> tuple[bool, str]:
        """只拍照、识别、规划，不动手臂。"""
        def job() -> None:
            self._begin()
            stage, nxt = self.pipe.preview(prompt=prompt, use_sam=use_sam)
            for text in nxt.why.values():
                self._log(f"抓不了：{text}")
            if nxt.plan is not None:
                self._log(f"看好了，第一个会抓{nxt.text}。")
            elif not stage.objects:
                self._log("木板上没有能抓的物体。")

        return self._start_job("planning", job)

    def start_run(self, picks: list[int] | None, look: str, speed: int, *, prompt: str = "", use_sam: bool = True, max_attempts: int = 60, only_one: bool = False) -> tuple[bool, str]:
        """像流水线一样抓。picks: 按这个顺序只抓这几个，None 是全部抓走。look: 这些编号是哪张照片上的。"""
        with self._lock:
            known = self._stage if self._stage is not None and look == self._look_id and not prompt else None
        if picks and known is None:
            return False, "木板上的东西已经重新认过了，请再选一次。"

        def job() -> None:
            self._begin()
            self._log(f"🔁 开始抓{f'选中的 {len(picks)} 个' if picks else '，一直到木板清空'}（速度 {speed}%）。")
            self.pipe.run(picks=picks or None, prompt=prompt, use_sam=use_sam, speed_percent=speed, max_attempts=max_attempts, only_one=only_one, known=known)

        return self._start_job("executing" if only_one else "looping", job)

    def start_park(self, speed: int) -> tuple[bool, str]:
        def job() -> None:
            self._reset_steps()
            self._set_step("park", "running")
            self._log("左臂回原位…")
            self.pipe.park(speed)
            self._set_step("park", "done")
            self._log("✅ 左臂已回到原位。")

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
        speed = int(np.clip(int(body.get("speed", 25)), 15, self.ctrl.speeds[-1]))

        if path == "/api/stop":
            self.ctrl.stop()
            self._send_json({"ok": True})
        elif path == "/api/plan":
            ok, msg = self.ctrl.start_plan(prompt, use_sam)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/run":
            picks = [int(v) for v in body.get("picks") or []]
            ok, msg = self.ctrl.start_run(picks or None, str(body.get("look", "")), speed, prompt=prompt, use_sam=use_sam)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path in ("/api/execute", "/api/loop"):          # 旧接口：抓走一个；清空木板
            ok, msg = self.ctrl.start_run(None, "", speed, prompt=prompt, use_sam=use_sam, max_attempts=int(body.get("max_cycles", 30)), only_one=path == "/api/execute")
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
