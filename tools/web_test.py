"""不碰真机，把网页控制台的每个按钮点一遍：相机画面是渲染的，手臂是仿真的，请求走真的 HTTP。

用法：python tools/web_test.py [场景编号]
检查：看一眼不动手臂；点选的物体按顺序抓、别的不碰；全部抓走；搬运途中急停，再回原位（手里有东西时不松手，第二次才张开）。
"""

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

from anygrasp_real.config import apply  # noqa: E402
from anygrasp_real.mind import Ready, SameProcess  # noqa: E402
from anygrasp_real.web.server import GraspController, Handler  # noqa: E402


class FakeCameras:
    def __init__(self, bench: C.Bench, photographer: C.Photographer) -> None:
        self.bench, self.photographer = bench, photographer

    def snap(self, frames: int) -> Ready:
        return Ready.of(self.photographer)

    def status(self):
        return {c: {"open": True, "serial": "fake", "error": ""} for c in ("cam_high", "cam_low")}

    def latest_jpeg(self, cam: str, overlay_roi: bool = True) -> bytes:
        return cv2.imencode(".jpg", self.bench.bg_clear[f"{cam}_bgr"])[1].tobytes()

    def close(self) -> None:
        pass


class FakeWatcher:
    def __init__(self, arm, rig) -> None:
        self.arm, self.rig, self.online = arm, rig, True

    def current_q_model(self):
        return self.arm.read() if self.online else None

    def snapshot(self):
        q, w = self.arm.read()
        parked, at_look = (bool(np.abs(q - p).max() < 0.08) for p in (self.rig.park, self.rig.look))
        return {"channel": "sim", "seen": self.online, "ctrl_mode": 1, "ctrl_text": "仿真", "arm_status": 0, "status_text": "正常", "teach_status": 0, "err_code": 0,
                "joints_deg": np.degrees(q).round(1).tolist(), "gripper_mm": round(w * 1000, 1), "parked": parked, "at_look": at_look, "error": ""}

    def close(self) -> None:
        pass


def main() -> None:
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    bench = C.Bench()
    items, world, arm, rng, _ = bench.scene(k, "flow")
    mind = SameProcess(bench.cfg)
    photographer = C.Photographer(bench, world, arm, rng, mind.brain.checker)
    watcher = FakeWatcher(arm, bench.cfg.left_arm)
    ctrl = GraspController(cameras=FakeCameras(bench, photographer), watcher=watcher, open_arm=lambda speed: arm, mind=mind)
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

    def wait(until=lambda s: False, limit: float = 150.0) -> dict:
        end = time.time() + limit
        while time.time() < end:
            s = call("/api/state")[1]
            if until(s) or not s["busy"]:
                return s
            time.sleep(0.02)
        raise SystemExit("等太久了：" + "\n".join(call("/api/state")[1]["logs"][-8:]))

    def check(what: str, ok: bool) -> None:
        print(("通过  " if ok else "失败  ") + what, flush=True)
        bad.extend([] if ok else [what])

    def under(o: dict) -> int | None:
        """网页上的这个物体，是仿真里的第几个。"""
        at = [apply(world.pose(j), np.concatenate([p.vertices for p in world.parts[j]]).mean(0)[None])[0][:2] if w == "board" else np.full(2, 9.0) for j, w in enumerate(world.where)]
        v = photographer.last["cam_high"]
        px = [np.hypot(*(v.project(apply(bench.cfg.T_left_board, np.array([[*a, 0.02]])))[0] - o["at"])) for a in at]
        return int(np.argmin(px)) if min(px) < 45 else None

    t0 = time.time()
    with urllib.request.urlopen(base + "/") as r:
        check("网页能打开", 'id="go"' in r.read().decode())
    with urllib.request.urlopen(base + "/stream/cam_high?roi=1") as r:
        check("实时画面有图", b"--frame" in r.read(64))
    s = call("/api/state")[1]
    check("一开始还没有认过的物体", s["stage"]["objects"] is None and s["speeds"] == [25, 50, 75, 100])
    q0 = arm.q.copy()

    call("/api/plan", {"prompt": "", "use_sam": True})
    s = wait()
    free = [o for o in s["stage"]["objects"] if o["state"] == "free"]
    check(f"看一眼：认出 {len(free)} 个能抓的，手臂没动", len(free) >= 2 and np.allclose(arm.q, q0) and s["error"] is None)
    check("每个物体都有轮廓、编号和大小", all(len(o["outline"]) >= 3 and len(o["at"]) == 2 and len(o["mm"]) == 3 for o in free) and len({o["id"] for o in free}) == len(free))
    check("网页要显示的数都有", all(n in (s["plan_summary"] or {}) for n in ("grasp_score", "grasp_width_mm", "min_obs_clearance_mm")) and s["scene_info"]["basket_found"])
    with urllib.request.urlopen(base + s["overview_url"]) as r:
        check("示意图能打开", r.read(4) == b"\x89PNG")

    picks = [o["id"] for o in free[::-1][:2]]              # 选两个，故意倒着点
    want = [under(o) for o in free[::-1][:2]]
    code, _ = call("/api/run", {"picks": picks, "look": "旧的照片", "speed": 100})
    check("选的是旧照片上的东西：不动，请人重选", code == 409)
    code, _ = call("/api/run", {"picks": picks, "look": s["stage"]["look"], "speed": 100})
    busy_code, _ = call("/api/run", {"speed": 100})
    seen: list[int] = []

    def follow(s: dict) -> bool:
        now = [o["id"] for o in s["stage"]["objects"] or [] if o["state"] == "now"]
        seen.extend(i for i in now if not seen or seen[-1] != i)
        return False

    s = wait(follow)
    arm.calm()
    gone = [j for j, w in enumerate(world.where) if w != "board"]
    print(f"      选了 {picks}（仿真里第 {want} 个），先后抓 {seen}，离开木板的是第 {gone} 个")
    check("按点的顺序抓，只碰选中的", code == 200 and s["error"] is None and seen[:1] == picks[:1] and set(seen) <= set(picks) and set(gone) <= {j for j in want if j is not None})
    check("忙的时候拒绝别的任务", busy_code == 409)
    check(f"计数和平均时间（{s['cycle_count']} 个，每个 {s['run']['seconds']} 秒）", s["cycle_count"] == len(gone) and s["run"]["seconds"] > 0)
    check("抓完停在拍照位，画面上还能接着选", s["arm"]["at_look"] and not s["busy"] and s["stage"]["look"] != "")

    call("/api/run", {"speed": 50, "look": s["stage"]["look"]})
    s = wait(lambda s: s["steps"][5]["status"] == "running")
    time.sleep(0.15)
    call("/api/stop", {})
    s = wait()
    held, up = world.touching(), not s["arm"]["parked"] and not s["arm"]["at_look"]
    check(f"搬运途中急停：停在半空（{'夹着东西' if held else '手里是空的'}）", up and bool(s["error"]))
    code, _ = call("/api/run", {"speed": 50})
    s = wait()
    check("没回原位之前不让继续抓", "原位" in (s["error"] or ""))
    call("/api/park", {"speed": 25})
    s = wait()
    check("急停后回原位" + ("，手里的东西没有松" if held else ""), s["arm"]["parked"] and s["error"] is None and world.touching() == held)
    call("/api/park", {"speed": 25})
    s = wait()
    check("再点一次回原位，手指张开", s["arm"]["gripper_mm"] > 85)

    if held:                       # 仿真里松手后东西会掉在停靠位旁边，不再计入
        arm.calm()
    left = len(world.on_board())
    call("/api/run", {"speed": 100})
    s = wait()
    arm.calm()
    check(f"全部抓走：剩下的 {left} 个，抓完还有 {len(world.on_board())} 个", s["error"] is None and s["arm"]["at_look"] and len(world.on_board()) <= max(0, left - 1))

    watcher.online = False
    call("/api/run", {"speed": 25})
    s = wait()
    check("读不到关节角时不动手臂", "CAN" in (s["error"] or ""))
    print("\n".join(s["logs"]) if bad or "-v" in sys.argv else "")
    print(f"物体 {[n for n, _, _ in items]}，用时 {time.time() - t0:.0f}s，" + (f"有 {len(bad)} 项没通过" if bad else "全部通过"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
