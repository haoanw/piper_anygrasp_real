"""纯被动 SocketCAN 监听左臂 can_l_follower 实时关节角、夹爪与状态（绝不发帧，绝不阻塞控制进程）。"""

from __future__ import annotations

import struct
import threading
import time
from typing import Any

import numpy as np

from ..config import ArmRig

CTRL_MODES = {0: "待机", 1: "CAN指令控制", 2: "示教模式", 3: "以太网", 4: "WIFI", 5: "遥控", 6: "联动示教", 7: "离线轨迹"}
ARM_STATUS = {0: "正常", 1: "急停", 2: "无解", 3: "奇异点", 4: "目标超限", 5: "关节通信异常", 6: "抱闸未开", 7: "碰撞", 8: "过速", 9: "状态异常", 10: "过温", 11: "过流"}


class LeftArmWatcher:
    """被动监听 SocketCAN 反馈帧（0x2A1 状态, 0x2A5~0x2A7 关节1-6, 0x2A8 夹爪）。"""

    def __init__(self, rig: ArmRig) -> None:
        self.rig = rig
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._raw_deg = np.full(6, np.nan, dtype=np.float64)
        self._gripper_mm = float("nan")
        self._ctrl_mode = -1
        self._arm_status = -1
        self._teach_status = -1
        self._err_code = 0
        self._last_seen = 0.0
        self._error = ""
        self._thread = threading.Thread(target=self._run, name="can-watch", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._closing.set()
        self._thread.join(2.0)

    def current_q_model(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            if time.monotonic() - self._last_seen > 1.0 or not np.all(np.isfinite(self._raw_deg)):
                return None
            q_raw = np.deg2rad(self._raw_deg.copy())
            q_model = self.rig.raw_to_model(q_raw)
            w_m = (self._gripper_mm * 0.001) if np.isfinite(self._gripper_mm) else 0.095
            return q_model, float(np.clip(w_m, 0.0, 0.10))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            seen = (time.monotonic() - self._last_seen) < 1.0
            has_q = bool(seen and np.all(np.isfinite(self._raw_deg)))
            q_model_deg = None
            parked = at_look = False
            if has_q:
                q_m = self.rig.raw_to_model(np.deg2rad(self._raw_deg))
                q_model_deg = [round(float(np.rad2deg(v)), 1) for v in q_m]
                parked, at_look = (bool(np.max(np.abs(q_m - q)) < 0.08) for q in (self.rig.park, self.rig.look))
            return {
                "channel": self.rig.channel,
                "seen": seen,
                "ctrl_mode": self._ctrl_mode,
                "ctrl_text": CTRL_MODES.get(self._ctrl_mode, f"模式{self._ctrl_mode}") if seen else "离线",
                "arm_status": self._arm_status,
                "status_text": ARM_STATUS.get(self._arm_status, f"状态{self._arm_status}") if seen else "无反馈",
                "teach_status": self._teach_status,
                "err_code": self._err_code,
                "joints_deg": q_model_deg,
                "gripper_mm": round(float(self._gripper_mm), 1) if (seen and np.isfinite(self._gripper_mm)) else None,
                "parked": parked,
                "at_look": at_look,             # 停在拍照位：抓完一轮就停在这里
                "error": self._error,
            }

    def _run(self) -> None:
        import can

        filters = [{"can_id": cid, "can_mask": 0x7FF} for cid in (0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8)]
        while not self._closing.is_set():
            bus = None
            try:
                bus = can.interface.Bus(channel=self.rig.channel, interface="socketcan", can_filters=filters)
                with self._lock:
                    self._error = ""
                while not self._closing.is_set():
                    msg = bus.recv(timeout=0.25)
                    if msg is None or len(msg.data) < 8:
                        continue
                    cid = msg.arbitration_id
                    d = msg.data
                    now = time.monotonic()
                    with self._lock:
                        self._last_seen = now
                        if cid == 0x2A1:
                            self._ctrl_mode = int(d[0])
                            self._arm_status = int(d[1])
                            self._teach_status = int(d[5])
                            self._err_code = int(d[6])
                        elif cid == 0x2A5:
                            j1, j2 = struct.unpack(">ii", d)
                            self._raw_deg[0] = j1 * 0.001
                            self._raw_deg[1] = j2 * 0.001
                        elif cid == 0x2A6:
                            j3, j4 = struct.unpack(">ii", d)
                            self._raw_deg[2] = j3 * 0.001
                            self._raw_deg[3] = j4 * 0.001
                        elif cid == 0x2A7:
                            j5, j6 = struct.unpack(">ii", d)
                            self._raw_deg[4] = j5 * 0.001
                            self._raw_deg[5] = j6 * 0.001
                        elif cid == 0x2A8:
                            # 夹爪角度/宽度：高 4 字节为微米级有符号整数（单位 0.001 mm）
                            g_um = struct.unpack(">i", d[:4])[0]
                            self._gripper_mm = g_um * 0.001
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
                self._closing.wait(1.5)
            finally:
                if bus is not None:
                    try:
                        bus.shutdown()
                    except Exception:
                        pass
