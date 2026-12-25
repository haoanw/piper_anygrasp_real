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

import cv2
import numpy as np

from .. import RUNS_DIR
from ..brain import Stage
from ..config import load_bench_config
from ..mind import OtherProcess
from ..dryrun import DryRun
from ..touch import Level, Touch
from ..pipeline import FULL_FRAMES, QUICK_FRAMES, SHADED, Arm, PickPipeline
from ..robot_left import OperatorStopped, RobotError, SafeLeftArm
from ..segment import SensingError
from .arm_watcher import LeftArmWatcher
from .camera_stream import LiveCameras

HTML_PATH = Path(__file__).with_name("index.html")
SPEEDS = (25, 50, 75, 100)  # 网页上能选的速度（百分比）
WATCHED_S = 10.0            # 这么久没人开着网页，就不自动看了
PEEK_S, CALM_S = 0.4, 15.0  # 没在抓的时候多久看一眼木板；老是说变了、重新认又没变，就慢慢放宽到这么久认一遍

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

    def __init__(self, *, cameras: Any = None, watcher: Any = None, open_arm: Callable[[int], ContextManager[Arm]] | None = None, mind: Any = None, watch: bool = True) -> None:
        """watch: 没在抓的时候，要不要自己看着木板、有变化就重新认。"""
        self.cfg = load_bench_config()
        self.mind = mind if mind is not None else OtherProcess(self.cfg)         # 看和想在另一个进程里，一启动就开始热身
        self.cameras = cameras if cameras is not None else LiveCameras(self.cfg)
        self.watcher = watcher if watcher is not None else LeftArmWatcher(self.cfg.left_arm)
        self.speeds = [v for v in SPEEDS if v <= int(self.cfg.safety["max_speed_percent"])]

        self._lock = threading.Lock()
        self._busy = False
        self._mode = "idle"  # idle | planning | executing | looping | parking | touching
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._steps: list[dict[str, str]] = [{"key": k, "name": n, "status": "idle"} for k, n in STEPS_TEMPLATE]
        self._logs: collections.deque[str] = collections.deque(maxlen=240)
        self._last_error: str | None = None
        self._unclear = False                             # 上面那个错是因为画面看不清：看清了就自己消掉
        self._errors = 0                                  # 出过几次错：网页据此知道是不是新的
        self._ending = threading.Event()                  # 抓完手上这个就停
        self._held = False                                # 回了原位，但手里可能还夹着东西
        self._closing = threading.Event()
        self._eye = threading.Lock()                      # 谁在用相机认木板：抓取任务，或者没事时的自动看
        self._asked = time.monotonic()                    # 网页上次来问状态的时刻
        self._board = ""                                  # 木板现在怎么了：空的是正常；hand 上面有手；blind 看不清，后面跟着原因
        self._changed, self._calm = 0, 0.0                # 没在抓的时候：连着几眼说变了；老是白认的话，隔多久才认一遍
        self._last_pose, self._reached = None, False      # 上一眼时手臂在哪；上次认完以后有没有手伸进来过
        self._boot = f"{int(time.time())}"                # 物体的编号只在后台这次开着的时候有效
        self._stage: Stage | None = None                  # 最近一次认出来的东西
        self._look_id = ""                                # 它是哪张照片
        self._photo: bytes | None = None                  # 就是那张照片：网页从里面把每个物体剪成贴纸
        self._marks: dict[int, dict[str, Any]] = {}       # 从那以后，每个物体的状态变成了什么
        self._picks: list[int] | None = None              # 还要抓哪几个，按顺序
        self._goal = 0
        self._run: dict[str, Any] = {"placed": 0, "seconds": 0.0, "lost": 0}
        self._last_plan_summary: dict[str, Any] | None = None
        self._last_overview: Path | None = None
        self._last_run_id: str = ""
        self._cycle_count: int = 0
        self._history: tuple[float, list[dict[str, str]]] = (-1e9, [])
        self._dry = False                                 # 正在空跑测速：没有真的抓东西，不算进竹篮的数目
        doing = dict(
            snap=self.cameras.snap,
            mind=self.mind,
            read_pose=self._current_pose,
            open_arm=open_arm or self._open_arm,
            new_run_dir=self._new_run_dir,
            log=self._log,
            step=self._set_step,
            publish=self._publish,
            stopped=self._stop_event.is_set,
            enough=self._ending.is_set,
        )
        self.pipe, self.dry, self.touch = PickPipeline(self.cfg, **doing), DryRun(self.cfg, **doing), Touch(self.cfg, **doing)
        self._level = Level.saved()             # 手实际比算出来的高多少，量过才有
        self.pipe.lift_m = self.dry.lift_m = self._level.lift_m if self._level is not None else 0.0
        self._log("准备好了。")
        self._watcher = threading.Thread(target=self._watch_board, name="board-watch", daemon=True)
        if watch:
            self._watcher.start()

    def close(self) -> None:
        self._closing.set()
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
            raise RobotError("左臂没有连上。检查左臂的电源和 CAN 线，再点一次")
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
        photo = cv2.imencode(".jpg", info["photo"], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes() if "photo" in info else None
        with self._lock:
            if "stage" in info:
                self._photo = photo
                self._stage, self._look_id, self._marks, self._last_plan_summary = info["stage"], f"{self._boot}.{info['stage'].number}", {}, None
                self._board = ""
            if "run_id" in info:
                self._last_run_id = info["run_id"]
            for number, text in (info.get("why") or {}).items():
                self._marks[number] = {"state": "cant", "why": text}
            for number, text in (info.get("notes") or {}).items():
                self._marks[number] = {**self._marks.get(number, {}), "note": text}
            if "now" in info:
                self._marks[info["now"]] = {"state": "now"}
            if info.get("done") is not None:
                self._marks[info["done"]] = {"state": "done"}
            if "picks" in info:
                self._picks = list(info["picks"]) if info["picks"] is not None else None
            if "goal" in info:
                self._goal = info["goal"]
            if "placed" in info:
                self._cycle_count += 0 if self._dry else info["placed"] - self._run["placed"]
                self._run["placed"] = info["placed"]
            if "seconds" in info:
                self._run["seconds"] = round(info["seconds"], 2)
            if "lost" in info:
                self._run["lost"] = info["lost"]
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
        history, shown, trouble, page = self._list_history(), self.overview_path(), self.watcher.trouble(), int(HTML_PATH.stat().st_mtime)
        self._asked = time.monotonic()
        now = self.watcher.current_q_model()
        holding = trouble is None and now is not None and self.pipe.may_hold(*now)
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
                "area": self.cameras.board_outline(),           # 能抓的范围，画在俯视画面上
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
                "errors": self._errors,
                "trouble": trouble,             # 左臂现在为什么不能动、该怎么办；能动是 null
                "board": self._board,
                "ending": self._ending.is_set() and self._busy,
                "dry": self._dry and self._busy,
                "held": self._held,             # 已经回了原位，但手里可能还夹着东西：再回一次原位就会松开
                "holding": holding and not self._busy,          # 停在半路，手里可能夹着东西
                "lift": None if self._level is None else {"mm": round(1000.0 * self._level.lift_m, 1), "when": self._level.when, "touched": bool(self._level.spots)},
                "page": page,                   # 网页文件变了，开着的网页就自己刷新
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

    def photo(self) -> bytes | None:
        with self._lock:
            return self._photo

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
        if self._busy:
            self._log("🛑 按了急停。")

    def finish(self) -> None:
        """抓完手上这个就停。"""
        if self._busy and self._mode == "looping" and not self._ending.is_set():
            self._ending.set()
            self._log("抓完手上这个就停。")

    # ---- 没在抓的时候，自己看着木板 ----
    def _watch_board(self) -> None:
        """东西放好、手拿开以后，自动认一遍，网页上直接就能选。不动手臂。"""
        wait = PEEK_S
        while not self._closing.wait(wait):
            wait = PEEK_S
            if self._busy or time.monotonic() - self._asked > WATCHED_S or not self._eye.acquire(blocking=False):
                continue
            try:
                self._peek()
            except SensingError as exc:
                self._board, wait = f"blind {exc}", 1.5
            except Exception as exc:
                self._board, wait = f"blind {exc}", 3.0
            finally:
                self._eye.release()

    def _peek(self) -> None:
        now = self.watcher.current_q_model()
        if now is None or not all(c["open"] for c in self.cameras.status().values()):
            self._board = ""                              # 网页上另外会说左臂没连上、相机没画面
            return
        moved, self._last_pose = self._last_pose is None or float(np.abs(now[0] - self._last_pose).max()) > 0.004, now[0]
        if moved:                                         # 有人正在搬手臂，等它停下
            return
        shown = self._stage
        aside = shown is not None and shown.hidden > SHADED and float(np.abs(now[0] - shown.seen_from).max()) > 0.05       # 刚才挡着木板的手臂挪开了
        if shown is not None and not aside:
            look = self.mind.ask("glance", self.cameras.snap(QUICK_FRAMES).result()["cam_high"], *now).result()
            if look.hand:
                self._board, self._changed, self._reached = "hand", 0, True
                return
            if look.ok and not self._reached:             # 有手伸进来过就要重新认：放上一张薄的、拿走一片，这一眼看不出来
                self._calm = 0.0
                self._clear_sight()
                return
            self._changed += 1
            if self._changed < 2 + self._calm / PEEK_S:           # 连着两眼都说变了，才重新认；刚认过又说变了，就再等等
                return
            self._calm = min(CALM_S, 2.0 * self._calm + 0.8)
        views = self.cameras.snap(FULL_FRAMES).result()
        self._publish(stage=self.mind.ask("see", views, *now, idle=True).result(), photo=views["cam_high"].rgb_bgr)
        self._reached = False
        self._clear_sight()

    def _clear_sight(self) -> None:
        """又看得清了：之前因为看不清报的错，不用再挂着。"""
        self._board, self._changed = "", 0
        with self._lock:
            if self._unclear:
                self._last_error, self._unclear = None, False

    def _start_job(self, mode: str, target: Callable[[], None]) -> tuple[bool, str]:
        with self._lock:
            if self._busy:
                return False, "左臂正在忙，等它做完，或者先点急停。"
            self._busy = True
            self._mode = mode
            self._last_error, self._unclear = None, False
            self._held = False
            self._stop_event.clear()
            self._ending.clear()

        def _runner() -> None:
            error, unclear = None, False
            try:
                with self._eye:                           # 自动看的那一遍没看完，就等它看完（不到两秒）
                    target()
            except OperatorStopped as exc:
                error = str(exc)
                self._log(f"🛑 {exc}。")
            except SensingError as exc:
                error, unclear = str(exc), True
                self._log(f"⚠️ {exc}。")
            except RobotError as exc:
                error = str(exc)
                self._log(f"⚠️ {exc}。")
            except Exception as exc:
                error = str(exc)
                self._log(f"❌ 运行出错：{exc}")
                traceback.print_exc()
            finally:
                with self._lock:
                    self._last_error, self._unclear = error, unclear
                    self._errors += error is not None
                    self._busy = False
                    self._mode = "idle"
                    self._picks = None

        self._worker = threading.Thread(target=_runner, name=f"job-{mode}", daemon=True)
        self._worker.start()
        return True, "ok"

    def _begin(self) -> None:
        self._reset_steps()
        with self._lock:
            self._run = {"placed": 0, "seconds": 0.0, "lost": 0}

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
            known = self._stage if not prompt else None
        if picks and (known is None or not look.startswith(self._boot + ".")):
            return False, "后台刚重启过，请再选一次。"
        if (bad := self.watcher.trouble()) is not None:
            return False, f"{bad['title']}。{bad['todo']}"

        def job() -> None:
            self._begin()
            self._log(f"🔁 开始抓{f'选中的 {len(picks)} 个' if picks else '，一直到木板清空'}（速度 {speed}%）。")
            self.pipe.run(picks=picks or None, prompt=prompt, use_sam=use_sam, speed_percent=speed, max_attempts=max_attempts, only_one=only_one,
                          known=self._stage if known is not None else None)

        return self._start_job("executing" if only_one else "looping", job)

    def start_dry(self, speed: int, count: int) -> tuple[bool, str]:
        """空跑测速：左臂真的动，抓的是假想的盒子。"""
        if (bad := self.watcher.trouble()) is not None:
            return False, f"{bad['title']}。{bad['todo']}"

        def job() -> None:
            self._begin()
            self._dry = True
            try:
                self._log(f"空跑测速：假想 {count} 个盒子，速度 {speed}%，不夹东西。")
                self.dry.measure(speed, count)
            finally:
                self._publish(placed=0, lost=0)
                with self._lock:
                    self._dry, self._stage = False, None              # 刚才网页上是假想的盒子，马上重新认真的

        return self._start_job("looping", job)

    def start_touch(self) -> tuple[bool, str]:
        """在空木板上轻点几下，量指尖的真实高度。左臂会动。"""
        if (bad := self.watcher.trouble()) is not None:
            return False, f"{bad['title']}。{bad['todo']}"

        def job() -> None:
            self._begin()
            self._log("量手的高度：左臂合着手指，在空木板上轻点几下。")
            self._level = self.touch.level()
            self.pipe.lift_m = self.dry.lift_m = self._level.lift_m

        return self._start_job("touching", job)

    def start_park(self, speed: int) -> tuple[bool, str]:
        if (bad := self.watcher.trouble()) is not None:
            return False, f"{bad['title']}。{bad['todo']}"

        def job() -> None:
            self._reset_steps()
            self._set_step("park", "running")
            self._log("左臂回原位…")
            self._held = self.pipe.park(speed)
            self._set_step("park", "done")
            self._log("✅ 左臂已回到原位。")

        return self._start_job("parking", job)


class Handler(BaseHTTPRequestHandler):
    ctrl: GraspController

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_bytes(self, data: bytes, ctype: str, code: int = 200) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):          # 网页没等到就关了
            pass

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
        elif path == "/api/photo":
            photo = self.ctrl.photo()
            if photo is None:
                self._send_json({"error": "no photo yet"}, 404)
            else:
                self._send_bytes(photo, "image/jpeg")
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
        elif path == "/api/finish":
            self.ctrl.finish()
            self._send_json({"ok": True})
        elif path == "/api/plan":
            ok, msg = self.ctrl.start_plan(prompt, use_sam)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/run":
            picks = [int(v) for v in body.get("picks") or []]
            ok, msg = self.ctrl.start_run(picks or None, str(body.get("look", "")), speed, prompt=prompt, use_sam=use_sam)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/touch":
            ok, msg = self.ctrl.start_touch()
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
        elif path == "/api/dry":
            ok, msg = self.ctrl.start_dry(speed, int(np.clip(int(body.get("count", 5)), 1, 5)))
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
