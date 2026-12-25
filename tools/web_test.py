"""不碰真机，把网页控制台的每个按钮点一遍：相机画面是渲染的，手臂是仿真的，请求走真的 HTTP。

用法：python tools/web_test.py [场景编号]
检查：没事时自己看着木板，东西变了就重新认；从断电趴着的姿势直接开始；点选的物体按顺序抓、别的不碰；抓完手上这个就停；
搬运途中急停，再回原位（手里有东西时不松手，第二次才张开）；全部抓走；量手的高度；示教、断线时不动手臂。
"""

import dataclasses
import json
import sys
import tempfile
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

from anygrasp_real import touch  # noqa: E402
from anygrasp_real.mind import Ready, SameProcess  # noqa: E402
from anygrasp_real.segment import SensingError  # noqa: E402
from anygrasp_real.web.arm_watcher import FRAMES, LeftArmWatcher  # noqa: E402
from anygrasp_real.web.server import GraspController, Handler  # noqa: E402

ASLEEP = np.radians([-0.03, -1.83, 1.79, -3.84, 22.02, 22.09])      # 真机断电趴着时的关节角（2026-12-24 05:32 量的），关节 2、3 在限位外面


class FakeCameras:
    def __init__(self, bench: C.Bench, photographer: C.Photographer) -> None:
        self.bench, self.photographer, self.light = bench, photographer, 1.0

    def snap(self, frames: int) -> Ready:
        return Ready.of(self._shoot)

    def _shoot(self) -> dict:
        views = self.photographer()
        return views if self.light == 1.0 else {n: dataclasses.replace(v, rgb_bgr=(v.rgb_bgr * self.light).astype(np.uint8)) for n, v in views.items()}

    def status(self):
        return {c: {"open": True, "serial": "fake", "error": ""} for c in ("cam_high", "cam_low")}

    def latest_jpeg(self, cam: str, overlay_roi: bool = True) -> bytes:
        return cv2.imencode(".jpg", self.bench.bg_clear[f"{cam}_bgr"])[1].tobytes()

    def board_outline(self) -> list[list[int]]:
        return [[0, 90], [210, 90], [200, 365], [0, 365]]

    def close(self) -> None:
        pass


class FakeWatcher(LeftArmWatcher):
    """判断全用真的代码，只是读数来自仿真的手臂。"""

    def __init__(self, arm, rig) -> None:
        self.arm, self.online, self.modes = arm, True, (1, 0, 0)          # 控制模式、手臂状态、示教状态
        super().__init__(rig)

    def _run(self) -> None:
        pass

    def _feed(self) -> None:
        q, w = self.arm.read()
        with self._lock:
            self._raw_deg[:], self._gripper_mm = np.degrees(self.rig.model_to_raw(q)), w * 1000.0
            self._ctrl_mode, self._arm_status, self._teach_status = self.modes
            self._last_seen = dict.fromkeys(FRAMES, time.monotonic() if self.online else -9.0)

    def current_q_model(self):
        self._feed()
        return super().current_q_model()

    def snapshot(self):
        self._feed()
        return super().snapshot()


def main() -> None:
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    bench = C.Bench()
    items, world, arm, rng, _ = bench.scene(k, "flow")
    mind = SameProcess(bench.cfg)
    photographer = C.Photographer(bench, world, arm, rng, mind.brain.checker)
    watcher = FakeWatcher(arm, bench.cfg.left_arm)
    touch.FILE = Path(tempfile.mkdtemp(prefix="web_test_")) / "touch.json"          # 真机量的那个不能动，也不用在仿真里
    ctrl = GraspController(cameras=FakeCameras(bench, photographer), watcher=watcher, open_arm=lambda speed: arm, mind=mind, watch=False)
    arm.stop_event = ctrl._stop_event
    arm.q = arm.q_seen = ASLEEP.copy()                     # 从断电趴着开始
    arm._sent = [arm.q.copy()] * len(arm._sent)
    world.make_room(arm._pose(arm.q), np.random.default_rng(k))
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
        inside = cv2.fillPoly(np.zeros((480, 640), np.uint8), [np.array(o["outline"], np.int32)], 1) > 0
        share = {j: float((m & inside).sum()) for j, m in photographer.masks.items()}
        return max(share, key=share.get)

    t0 = time.time()
    with urllib.request.urlopen(base + "/") as r:
        check("网页能打开", 'id="go"' in r.read().decode())
    with urllib.request.urlopen(base + "/stream/cam_high?roi=1") as r:
        check("实时画面有图", b"--frame" in r.read(64))
    s = call("/api/state")[1]
    check("一开始还没有认过的物体", s["stage"]["objects"] is None and s["speeds"] == [25, 50, 75, 100])
    q0 = arm.q.copy()

    check("断电趴着算正常，不拦着", s["trouble"] is None and s["arm"]["pose"] == "folded")
    ctrl._peek()
    ctrl._peek()                                           # 第一眼只记下手臂停在哪
    s = call("/api/state")[1]
    first = s["stage"]
    with urllib.request.urlopen(base + "/api/photo") as r:          # 网页从这张照片里剪贴纸，按这个轮廓抠出竹篮
        still = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)
    ring = np.array(s["scene_info"]["basket_outline"])
    check(f"认物体的那张照片和竹篮的轮廓都能拿到（{len(ring)} 个点）", still.shape == (480, 640, 3) and len(ring) > 8 and cv2.contourArea(ring.astype(np.int32)) > 20000)
    check(f"没点任何按钮，自己认出了 {len(first['objects'] or [])} 个", bool(first["objects"]) and not s["busy"] and np.allclose(arm.q, q0))
    for _ in range(4):
        ctrl._peek()
    check("没变化就不重新认", call("/api/state")[1]["stage"]["look"] == first["look"])

    ctrl.cameras.light = 0.08                               # 关灯
    try:
        ctrl._peek()
    except SensingError as exc:
        ctrl._board = f"blind {exc}"
    s = call("/api/state")[1]
    call("/api/run", {"speed": 25, "look": s["stage"]["look"]})
    check("关了灯：说太暗，不动手臂", "太暗" in s["board"] and "太暗" in (wait()["error"] or "") and np.allclose(arm.q, q0))
    ctrl.cameras.light = 1.0
    ctrl._peek()
    s = call("/api/state")[1]
    check("开了灯，自己恢复", s["board"] == "" and s["error"] is None and s["stage"]["look"] == first["look"])

    call("/api/plan", {"prompt": "", "use_sam": True})
    s = wait()
    free = [o for o in s["stage"]["objects"] if o["state"] == "free"]
    check("重新看一眼，编号不变", {o["id"] for o in free} & {o["id"] for o in first["objects"]} != set())
    check(f"看一眼：认出 {len(free)} 个能抓的，手臂没动", len(free) >= 2 and np.allclose(arm.q, q0) and s["error"] is None)
    check("每个物体都有轮廓、编号和大小", all(len(o["outline"]) >= 3 and len(o["at"]) == 2 and len(o["mm"]) == 3 for o in free) and len({o["id"] for o in free}) == len(free))
    check("网页要显示的数都有", all(n in (s["plan_summary"] or {}) for n in ("grasp_score", "grasp_width_mm", "min_obs_clearance_mm")) and s["scene_info"]["basket_found"])
    with urllib.request.urlopen(base + s["overview_url"]) as r:
        check("示意图能打开", r.read(4) == b"\x89PNG")

    chosen = free[::-1][: min(2, len(free) - 1)]           # 选两个，故意倒着点；至少留一个，后面试急停要用
    picks, want = [o["id"] for o in chosen], [under(o) for o in chosen]
    code, _ = call("/api/run", {"picks": picks, "look": "旧的照片", "speed": 100})
    check("编号是后台重启以前的：不动，请人重选", code == 409)
    watcher.modes = (2, 11, 1)
    code, m = call("/api/run", {"picks": picks, "look": s["stage"]["look"], "speed": 100})
    check(f"正在拖动示教：不动，说清楚怎么办（{m.get('message')}）", code == 409 and "示教按钮" in m["message"] and np.allclose(arm.q, q0))
    watcher.modes = (1, 0, 0)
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
    check("按点的顺序抓，只碰选中的", code == 200 and s["error"] is None and (seen[:1] == picks[:1] or "放到后面" in "".join(s["logs"])) and set(seen) <= set(picks) and set(gone) <= {j for j in want if j is not None})
    check("忙的时候拒绝别的任务", busy_code == 409)
    # 掉到木板外面的，不算放进了竹篮，要说不见了
    check(f"计数和平均时间（{s['cycle_count']} 个，每个 {s['run']['seconds']} 秒，不见了 {s['run']['lost']} 个）", (s["cycle_count"] + s["run"]["lost"] == len(gone) or "没选的" in "".join(s["logs"])) and (s["run"]["seconds"] > 0 or not s["cycle_count"]))
    check("抓完停在拍照位，画面上还能接着选", s["arm"]["pose"] == "look" and not s["busy"] and s["stage"]["look"] != "")
    before = len(world.on_board())
    if before > 2:
        call("/api/run", {"speed": 100, "look": s["stage"]["look"]})
        s = wait(lambda s: s["steps"][4]["status"] == "running")
        call("/api/finish", {})
        s = wait()
        arm.calm()
        check(f"抓完手上这个就停：原来 {before} 个，现在 {len(world.on_board())} 个", s["error"] is None and s["arm"]["pose"] == "look" and before - len(world.on_board()) <= 1)

    call("/api/run", {"speed": 50, "look": s["stage"]["look"]})
    s = wait(lambda s: s["steps"][5]["status"] == "running")
    carrying = s["busy"]                                   # 剩下的都夹不起来时，走不到搬运这一步，急停这一项就测不到
    time.sleep(0.15)
    call("/api/stop", {})
    s = wait()
    firm, up = world.touching(), s["arm"]["pose"] == "away"
    held = firm or ctrl.pipe.may_hold(*arm.read())         # 手停在半空、手指没全张开的，也说可能夹着东西
    if carrying:
        check(f"搬运途中急停：停在半空（{'夹着东西' if held else '手里是空的'}）", up and bool(s["error"]))
    else:
        print("      （这个场景剩下的都夹不起来，没走到搬运，急停这一项没测到）")
    if held:
        q1 = arm.q.copy()
        call("/api/run", {"speed": 50})
        s = wait()
        check("手里夹着东西时不接着抓", "夹着东西" in (s["error"] or "") and np.allclose(arm.q, q1, atol=1e-3))
        call("/api/park", {"speed": 25})
        s = wait()
        check("回原位，手里的东西没有松", s["arm"]["pose"] == "park" and s["error"] is None and world.touching() == firm and s["held"])
        call("/api/park", {"speed": 25})
        s = wait()
        check("再点一次，手指张开", s["arm"]["gripper_mm"] > 85 and not s["held"])

    if held:                       # 仿真里松手后东西会掉在停靠位旁边，不再计入
        arm.calm()
    left = len(world.on_board())
    for t in mind.brain.things:                            # 当作上一轮都试够了、跳过了
        t.tries = 3
    call("/api/run", {"speed": 100})
    s = wait()
    arm.calm()
    logs, there = s["logs"], [o for o in s["stage"]["objects"] if o["state"] != "done"]
    logs = logs[max(i for i, line in enumerate(logs) if "开始抓" in line):]
    check("上一轮没抓起来的，再点一次会重新试", not left or any("次，抓" in line for line in logs) or not any("次没抓起来" in f"{o['why']}{o['note']}" for o in there))
    check(f"{'' if held else '急停以后直接接着抓。'}全部抓走：剩下的 {left} 个，抓完还有 {len(world.on_board())} 个，没抓的 {len(there)} 个都说了原因",
          s["error"] is None and s["arm"]["pose"] == "look" and all(o["note"] or o["why"] for o in there) and len(world.on_board()) <= max(len(there), left - 1))

    near, arm._near, t1 = arm._near, lambda T: T[2, 3] + C.K.TIP_Z_M * T[2, 2] < 0.08, arm.clock          # 平时手边没有东西就不算碰撞，这回要让手指真的碰到木板
    never = call("/api/state")[1]["lift"] is None
    code, _ = call("/api/touch", {})
    s = wait()
    arm._near = near
    lift, real = s["lift"] or {"mm": 0.0, "touched": False}, 1000.0 * arm.err[2, 3]
    check(f"量手的高度：量出来 {lift['mm']:+.1f} 毫米，仿真里其实是 {real:+.1f}，用了 {arm.clock - t1:.0f} 秒", code == 200 and never and s["error"] is None and lift["touched"]
          and abs(lift["mm"] - real) < 2.0 and s["arm"]["pose"] == "look" and abs(1000.0 * ctrl.pipe.lift_m - lift["mm"]) < 0.1 and touch.FILE.exists())

    count, there = s["cycle_count"], len(world.on_board())
    code, _ = call("/api/dry", {"speed": 100, "count": 2})
    s = wait()
    empty = len(world.on_board()) == there
    T, a = items[0][2], world.adr[0]                       # 人往木板上放回一个
    world.d.qpos[a : a + 7], world.where[0] = np.r_[T[:3, 3], C.K._quat(T[:3, :3])], "board"
    world.d.qvel[:] = 0.0
    C.K.mujoco.mj_forward(world.m, world.d)
    said = [line for line in s["logs"] if "空跑 2 个" in line]
    for _ in range(12):                                    # 空跑完，没事时自己看木板：真的东西要重新认出来
        ctrl._peek()
        time.sleep(0.05)
    s = call("/api/state")[1]
    seen = len([o for o in s["stage"]["objects"] if o["state"] != "done"])
    check(f"空跑测速：左臂走一遍，不碰东西，不算进数目，完了放上去的东西照样认得出来（认出 {seen} 个；{said[-1][11:42] if said else '没跑完'}）",
          code == 200 and s["error"] is None and bool(said) and s["cycle_count"] == count and empty and seen >= 1)

    watcher.online = False
    code, m = call("/api/run", {"speed": 25})
    check("读不到关节角时不动手臂", code == 409 and "CAN" in m["message"])
    print("\n".join(s["logs"]) if bad or "-v" in sys.argv else "")
    print(f"物体 {[n for n, _, _ in items]}，用时 {time.time() - t0:.0f}s，" + (f"有 {len(bad)} 项没通过" if bad else "全部通过"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
