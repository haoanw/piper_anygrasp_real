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
from typing import Any

import numpy as np

from .. import RUNS_DIR
from ..cameras import save_snapshot
from ..collision import CollisionChecker
from ..config import load_bench_config
from ..grasp import ContactGraspNetEstimator, GeometricGraspEstimator
from ..kinematics import PiperKinematics
from ..perception import perceive_scene
from ..planner import PickToBasketPlanner, PlannedPickAndPlace
from ..robot_left import OperatorStopped, RobotError, SafeLeftArm
from ..visualize import render_overview
from .arm_watcher import LeftArmWatcher
from .camera_stream import LiveCameras

HTML_PATH = Path(__file__).with_name("index.html")

STEPS_TEMPLATE = [
    ("capture", "双目采集"),
    ("perceive", "木板与竹篮感知"),
    ("grasp", "抓取位姿推理"),
    ("plan", "8段避障规划"),
    ("approach", "接近并抓取"),
    ("lift", "抬起飞越提手"),
    ("drop", "篮内安全投放"),
    ("park", "返回停靠位"),
]


class GraspController:
    """线程安全的抓取任务编排器：支持只读观测规划、单次执行、连续清空与随时急停。"""

    def __init__(self) -> None:
        self.cfg = load_bench_config()
        self.kin = PiperKinematics(self.cfg.left_arm)
        self.checker = CollisionChecker(self.cfg, self.kin)
        self.planner = PickToBasketPlanner(self.cfg, self.kin, self.checker)
        self.cameras = LiveCameras(self.cfg)
        self.watcher = LeftArmWatcher(self.cfg.left_arm)

        self._lock = threading.Lock()
        self._busy = False
        self._mode = "idle"  # idle | planning | executing | looping | parking
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._steps: list[dict[str, str]] = [{"key": k, "name": n, "status": "idle"} for k, n in STEPS_TEMPLATE]
        self._logs: collections.deque[str] = collections.deque(maxlen=160)
        self._last_error: str | None = None
        self._last_plan: PlannedPickAndPlace | None = None
        self._last_plan_summary: dict[str, Any] | None = None
        self._last_scene_info: dict[str, Any] | None = None
        self._last_overview: Path | None = None
        self._last_overview_ts: float = 0.0
        self._last_run_id: str = ""
        self._cycle_count: int = 0
        self._log("系统已就绪。建议先点击「观测并规划（只读）」核验抓取位姿与竹篮提手避障图。")

    def close(self) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(3.0)
        self.watcher.close()
        self.cameras.close()

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self._lock:
            self._logs.append(line)

    def _reset_steps(self) -> None:
        with self._lock:
            for s in self._steps:
                s["status"] = "idle"

    def _set_step(self, key: str, status: str) -> None:
        with self._lock:
            for s in self._steps:
                if s["key"] == key:
                    s["status"] = status
                    break

    def _current_pose(self) -> tuple[np.ndarray, float]:
        got = self.watcher.current_q_model()
        if got is not None:
            return got
        self._log("警告：CAN 暂未读到实时关节角，回退使用标定停靠位 park_rad。")
        return self.cfg.left_arm.park.copy(), float(self.cfg.safety["gripper_open_m"])

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "busy": self._busy,
                "mode": self._mode,
                "stopping": self._stop_event.is_set(),
                "cameras": self.cameras.status(),
                "arm": self.watcher.snapshot(),
                "steps": [dict(s) for s in self._steps],
                "has_ready_plan": self._last_plan is not None,
                "plan_summary": self._last_plan_summary,
                "scene_info": self._last_scene_info,
                "overview_url": f"/api/overview?t={int(self._last_overview_ts * 1000)}" if self._last_overview else None,
                "run_id": self._last_run_id,
                "cycle_count": self._cycle_count,
                "error": self._last_error,
                "logs": list(self._logs)[-80:],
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

    def stop(self) -> None:
        self._stop_event.set()
        self._log("🛑 收到急停/停止指令！正在立即中断任务并锁定左臂当前位置...")

    def _start_job(self, mode: str, target, *args) -> tuple[bool, str]:
        with self._lock:
            if self._busy:
                return False, f"当前正在执行 [{self._mode}]，请先等待完成或点击急停。"
            self._busy = True
            self._mode = mode
            self._last_error = None
            self._stop_event.clear()

        def _runner() -> None:
            try:
                target(*args)
            except OperatorStopped as exc:
                self._log(f"🛑 已安全停止：{exc}")
                with self._lock:
                    self._last_error = str(exc)
            except RobotError as exc:
                self._log(f"⚠️ 硬件安全拦截：{exc}")
                with self._lock:
                    self._last_error = str(exc)
            except Exception as exc:
                self._log(f"❌ 运行出错：{exc}")
                traceback.print_exc()
                with self._lock:
                    self._last_error = str(exc)
            finally:
                with self._lock:
                    self._busy = False
                    self._mode = "idle"

        self._worker = threading.Thread(target=_runner, name=f"job-{mode}", daemon=True)
        self._worker.start()
        return True, "ok"

    # ---- 核心步骤：观测与规划（严格只读）----
    def _do_plan(self, prompt: str, use_sam: bool) -> PlannedPickAndPlace | None:
        self._reset_steps()
        run_id = time.strftime("web_%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        self._set_step("capture", "running")
        self._log("正在从 cam_high + cam_low 采集对齐 RGB-D（7 帧中值降噪）...")
        q_cur, w_cur = self._current_pose()
        views = self.cameras.capture_views(num_depth_frames=7, timeout_s=6.0)
        save_snapshot(views, run_dir / "snapshot")
        self._set_step("capture", "done")

        if self._stop_event.is_set():
            raise OperatorStopped("规划在采集后被取消")

        self._set_step("perceive", "running")
        t0 = time.monotonic()
        scene = perceive_scene(self.cfg, views, self.checker, q_cur, w_cur, prompt=prompt, use_sam=use_sam)
        scene_info = {
            "num_objects": len(scene.objects),
            "objects": [
                {
                    "id": o.object_id,
                    "label": o.label,
                    "height_cm": round(o.height_m * 100.0, 1),
                    "centroid_m": [round(float(v), 3) for v in o.centroid_left],
                }
                for o in scene.objects
            ],
            "basket_rim_cm": round(scene.basket.rim_z_m * 100.0, 1),
            "basket_handle_cm": round(scene.basket.handle_max_z_m * 100.0, 1),
            "drop_xy_m": [round(float(v), 3) for v in scene.basket.drop_xy_m],
            "drop_z_cm": round(scene.basket.drop_z_m * 100.0, 1),
            "transit_z_cm": round(scene.basket.transit_z_m * 100.0, 1),
        }
        self._log(
            f"感知完成（{time.monotonic() - t0:.2f}s）：黄色木板内发现 {len(scene.objects)} 个物体；"
            f"竹篮篮沿 {scene_info['basket_rim_cm']}cm，拱形提手最高 {scene_info['basket_handle_cm']}cm。"
        )
        self._set_step("perceive", "done")

        if scene.selected is None:
            ov = render_overview(self.cfg, views, scene, [], None, run_dir / "overview.png")
            with self._lock:
                self._last_plan = None
                self._last_plan_summary = None
                self._last_scene_info = scene_info
                self._last_overview = ov
                self._last_overview_ts = time.time()
                self._last_run_id = run_id
            self._log("黄色木板内当前没有检测到可抓取物体。")
            return None

        if self._stop_event.is_set():
            raise OperatorStopped("规划在感知后被取消")

        self._set_step("grasp", "running")
        t1 = time.monotonic()
        cgn = ContactGraspNetEstimator(forward_passes=4)
        cands = cgn.propose(self.cfg, views, scene.selected, scene.scene_points_left)
        geo = GeometricGraspEstimator().propose(self.cfg, scene.selected)
        all_cands = cands + geo
        self._log(f"Contact-GraspNet 生成 {len(cands)} 个 6-DoF 抓取候选，几何兜底 {len(geo)} 个（{time.monotonic() - t1:.2f}s）。")
        self._set_step("grasp", "done")

        self._set_step("plan", "running")
        t2 = time.monotonic()
        plan, stats = self.planner.plan(scene, all_cands, q_cur, w_cur)
        ov = render_overview(self.cfg, views, scene, all_cands, plan, run_dir / "overview.png")

        summary = plan.to_summary() if plan is not None else None
        if summary is not None:
            summary["stats"] = stats
            (run_dir / "plan_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        with self._lock:
            self._last_plan = plan
            self._last_plan_summary = summary
            self._last_scene_info = scene_info
            self._last_overview = ov
            self._last_overview_ts = time.time()
            self._last_run_id = run_id

        if plan is None:
            self._set_step("plan", "error")
            self._log(f"❌ 规划失败（{time.monotonic() - t2:.2f}s）：未找到同时满足 IK 与避障的轨迹，统计={stats}")
            return None

        self._set_step("plan", "done")
        self._log(
            f"✅ 规划通过（{time.monotonic() - t2:.2f}s）| {plan.candidate.source} 抓宽={plan.candidate.width_m*1000:.1f}mm "
            f"| IK误差={plan.ik_pos_err_mm:.2f}mm | 最小障碍间隙={plan.min_obs_clearance_mm:.1f}mm"
        )
        return plan

    # ---- 真机执行已验证计划 ----
    def _do_execute_plan(self, plan: PlannedPickAndPlace, speed_percent: int) -> bool:
        speed_percent = int(np.clip(speed_percent, 15, 50))
        speed_rad_s = float(np.clip(speed_percent / 50.0 * 0.55, 0.18, 0.65))
        wp = plan.waypoints

        with SafeLeftArm(
            self.cfg.left_arm,
            moves=True,
            speed_percent=speed_percent,
            grip_force_n=float(self.cfg.safety["grip_force_n"]),
            stop_event=self._stop_event,
        ) as arm:
            # 确认左臂当前位置与规划起点一致（防止人手推过手臂后盲跑）
            q_now, _ = arm.read()
            if float(np.max(np.abs(q_now - wp["start"]))) > 0.12:
                raise RobotError("左臂位置已相对规划时发生变化，请先重新点击「观测并规划」")

            self._set_step("approach", "running")
            self._log(f"[真机] 张开夹爪至 {plan.open_width_m*1000:.0f}mm，移至木板上方与预抓位（速度 {speed_percent}%）...")
            arm.set_gripper(plan.open_width_m, wait_s=0.65)
            arm.move_to(wp["transit_pick"], max_joint_speed_rad_s=speed_rad_s, label="transit_pick")
            arm.move_to(wp["pregrasp"], max_joint_speed_rad_s=speed_rad_s * 0.85, label="pregrasp")
            self._log("[真机] 缓慢接近抓取点并闭合夹爪...")
            arm.move_path(plan.approach_path or [wp["grasp"]], max_joint_speed_rad_s=speed_rad_s * 0.55, label="approach_grasp")
            held_w = arm.adaptive_pinch(plan.open_width_m, min_width_m=0.001)
            self._log(f"[真机] 夹爪闭合实测开度 = {held_w*1000:.1f} mm")
            if held_w < float(self.cfg.safety["min_held_width_m"]):
                self._set_step("approach", "error")
                self._log("⚠️ 实测夹爪开度过小，可能未夹到物体，安全张开并返回停靠位。")
                arm.set_gripper(float(self.cfg.safety["gripper_open_m"]), wait_s=0.6)
                arm.move_to(wp["pregrasp"], max_joint_speed_rad_s=speed_rad_s * 0.7, label="abort_pre")
                arm.move_to(wp["park"], max_joint_speed_rad_s=speed_rad_s * 0.8, label="abort_park")
                return False
            self._set_step("approach", "done")

            self._set_step("lift", "running")
            self._log("[真机] 垂直抬起物体并飞越竹篮拱形提手...")
            arm.move_path(plan.lift_path or [wp["lift"]], max_joint_speed_rad_s=speed_rad_s * 0.65, label="lift_object")
            arm.move_to(wp["above_basket"], max_joint_speed_rad_s=speed_rad_s * 0.75, label="above_basket")
            self._set_step("lift", "done")

            self._set_step("drop", "running")
            self._log(f"[真机] 下降至篮内安全投放点（z={plan.drop_xyz_m[2]*100:.1f}cm）并松开夹爪...")
            arm.move_to(wp["drop"], max_joint_speed_rad_s=speed_rad_s * 0.60, label="drop")
            arm.set_gripper(float(self.cfg.safety["gripper_open_m"]), wait_s=0.75)
            self._set_step("drop", "done")

            self._set_step("park", "running")
            self._log("[真机] 撤离竹篮并返回左臂停靠位...")
            arm.move_to(wp["retreat_basket"], max_joint_speed_rad_s=speed_rad_s * 0.75, label="retreat_basket")
            arm.move_to(wp["park"], max_joint_speed_rad_s=speed_rad_s * 0.85, label="park")
            self._set_step("park", "done")

        with self._lock:
            self._last_plan = None  # 执行完清空旧计划，防止误重复执行旧位姿
            self._cycle_count += 1
        self._log("🎉 本轮抓取并投放到右边竹篮已安全完成！")
        return True

    def start_plan(self, prompt: str, use_sam: bool) -> tuple[bool, str]:
        return self._start_job("planning", self._do_plan, prompt, use_sam)

    def start_execute(self, prompt: str, use_sam: bool, speed: int, replan: bool = False) -> tuple[bool, str]:
        def _job() -> None:
            with self._lock:
                plan = None if replan else self._last_plan
            if plan is None:
                plan = self._do_plan(prompt, use_sam)
            if plan is None:
                return
            self._do_execute_plan(plan, speed)

        return self._start_job("executing", _job)

    def start_loop(self, prompt: str, use_sam: bool, speed: int, max_cycles: int = 12) -> tuple[bool, str]:
        def _job() -> None:
            self._log(f"🔁 启动连续清空模式（最多 {max_cycles} 轮，速度 {speed}%）...")
            for i in range(1, max_cycles + 1):
                if self._stop_event.is_set():
                    raise OperatorStopped("连续清空已停止")
                self._log(f"--- 连续抓取第 {i}/{max_cycles} 轮 ---")
                plan = self._do_plan(prompt, use_sam)
                if plan is None:
                    self._log("连续清空结束：黄色木板已无剩余可抓物体或规划无解。")
                    break
                ok = self._do_execute_plan(plan, speed)
                if not ok:
                    self._log("本轮未抓稳，暂停连续清空以便人工检查。")
                    break
                time.sleep(0.8)

        return self._start_job("looping", _job)

    def start_park(self, speed: int) -> tuple[bool, str]:
        def _job() -> None:
            self._reset_steps()
            self._set_step("park", "running")
            speed_rad_s = float(np.clip(speed / 50.0 * 0.50, 0.18, 0.55))
            self._log(f"[真机] 正在将左臂安全移回停靠位并张开夹爪（速度 {speed}%）...")
            with SafeLeftArm(
                self.cfg.left_arm,
                moves=True,
                speed_percent=speed,
                grip_force_n=float(self.cfg.safety["grip_force_n"]),
                stop_event=self._stop_event,
            ) as arm:
                arm.set_gripper(float(self.cfg.safety["gripper_open_m"]), wait_s=0.6)
                arm.move_to(self.cfg.left_arm.park, max_joint_speed_rad_s=speed_rad_s, label="park")
            self._set_step("park", "done")
            self._log("✅ 左臂已回到停靠位。")

        return self._start_job("parking", _job)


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
        speed = int(body.get("speed", 25))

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
            max_cycles = int(body.get("max_cycles", 12))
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
