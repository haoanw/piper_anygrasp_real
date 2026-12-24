"""常驻双 RealSense D435（cam_high + cam_low）后台采图服务：支持低延迟 MJPEG 预览与按需瞬时对齐 RGB-D 抓拍。"""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np

from ..cameras import CameraView, FPS, FRAME_SIZE, TOP_CAMERAS, make_view
from ..config import BenchConfig, apply

STALE_FRAMES = 2            # 管道里最多压着这么多旧画面（只在相机给不出曝光时刻时用）


class Shot:
    """正在拍的一张照片。只收"要拍"之后才曝光的画面：手臂刚停下的时候，管道里还压着它在动时的旧画面。"""

    def __init__(self, cameras: "LiveCameras", frames: int, timeout_s: float) -> None:
        self.cameras, self.frames = cameras, max(1, int(frames))
        self.since_ms, self.end = time.time() * 1000.0, time.monotonic() + timeout_s
        self.depths: dict[str, list[np.ndarray]] = {c: [] for c in TOP_CAMERAS}
        self.color: dict[str, np.ndarray] = {}
        self.stale = dict.fromkeys(TOP_CAMERAS, STALE_FRAMES)

    def wants(self, cam: str, stamp_ms: float | None) -> bool:
        """这一帧要不要。stamp_ms: 曝光的时刻；相机给不出准确时刻时是 None，那就跳过管道里可能压着的几帧。"""
        if cam in self.color:
            return False
        if stamp_ms is not None:
            return stamp_ms >= self.since_ms
        self.stale[cam] -= 1
        return self.stale[cam] < 0

    def add(self, cam: str, depth: np.ndarray, color: np.ndarray) -> None:
        self.depths[cam].append(depth)
        if len(self.depths[cam]) >= self.frames:
            self.color[cam] = color

    def done(self) -> bool:
        return len(self.color) == len(TOP_CAMERAS) or time.monotonic() > self.end or bool(self.cameras.missing())

    def result(self) -> dict[str, CameraView]:
        while not self.done():
            time.sleep(0.003)
        self.cameras.forget(self)
        if len(self.color) < len(TOP_CAMERAS):
            gone = self.cameras.missing()
            raise RuntimeError(f"相机没有画面。看看线松没松，或者是不是被别的程序占用了（{'；'.join(gone)}）" if gone else "相机出图太慢。这张没拍成，再试一次")
        return {c: self.cameras.view(c, self.color[c], middle(self.depths[c], self.cameras.depth_scale(c))) for c in TOP_CAMERAS}


def _exposed_at(rs: Any, frames: Any) -> float | None:
    """这一组画面是什么时候曝光的（毫秒，和 time.time() 同一个钟）。相机没有对时的话返回 None。"""
    try:
        both = [f for f in (frames.get_depth_frame(), frames.get_color_frame()) if f]
        if all(f.get_frame_timestamp_domain() == rs.timestamp_domain.global_time for f in both):
            return min(f.get_timestamp() for f in both)
    except Exception:
        pass
    return None


def middle(depths: list[np.ndarray], scale: float) -> np.ndarray:
    """几帧原始深度逐像素取中值（米）。没测到的不参加，每一帧都没测到的是 NaN。"""
    d = np.stack(depths).astype(np.float32) * float(scale)
    d[(d <= 0.12) | (d >= 1.60)] = np.nan
    if len(d) == 1:
        return d[0]
    d.sort(axis=0)                                       # NaN 都排到最后
    n = np.isfinite(d).sum(axis=0)
    lo, hi = (np.take_along_axis(d, np.maximum(k, 0)[None], axis=0)[0] for k in ((n - 1) // 2, n // 2 - (n == 0)))
    return np.where(n > 0, 0.5 * (lo + hi), np.nan).astype(np.float32)


class LiveCameras:
    """后台保持两台 RealSense 持续出流，自动重连；网页预览与规划抓拍共享同一套管道，零开关机延迟。"""

    def __init__(self, cfg: BenchConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._jpegs: dict[str, bytes] = {}
        self._jpegs_roi: dict[str, bytes] = {}
        self._open: set[str] = set()
        self._errors: dict[str, str] = {}
        self._shots: list[Shot] = []
        self._intrinsics: dict[str, tuple[dict[str, Any], float]] = {}
        self._board_poly_high: np.ndarray | None = None
        self._threads = [
            threading.Thread(target=self._run, args=(cam,), name=f"rs-{cam}", daemon=True)
            for cam in TOP_CAMERAS
        ]
        for th in self._threads:
            th.start()

    def close(self) -> None:
        self._closing.set()
        for th in self._threads:
            th.join(5.0)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                cam: {
                    "open": cam in self._open,
                    "serial": self.cfg.cam_serial(cam),
                    "error": self._errors.get(cam, ""),
                }
                for cam in TOP_CAMERAS
            }

    def board_outline(self) -> list[list[int]] | None:
        """能抓的范围在俯视画面里的四个角。相机还没打开过时是 None。"""
        with self._lock:
            return self._board_poly_high.tolist() if self._board_poly_high is not None else None

    def missing(self) -> list[str]:
        with self._lock:
            return [f"{c}: {self._errors.get(c) or '未就绪'}" for c in TOP_CAMERAS if c not in self._open]

    def depth_scale(self, cam: str) -> float:
        with self._lock:
            return self._intrinsics[cam][1]

    def view(self, cam: str, color: np.ndarray, depth_m: np.ndarray) -> CameraView:
        with self._lock:
            intr = self._intrinsics[cam][0]
        return make_view(self.cfg, cam, color, depth_m, intr)

    def forget(self, shot: "Shot") -> None:
        with self._lock:
            self._shots = [x for x in self._shots if x is not shot]

    def latest_jpeg(self, cam: str, overlay_roi: bool = True) -> bytes | None:
        with self._lock:
            if overlay_roi and cam == "cam_high" and cam in self._jpegs_roi:
                return self._jpegs_roi[cam]
            return self._jpegs.get(cam)

    def snap(self, frames: int, timeout_s: float = 6.0) -> "Shot":
        """从现在起拍一张：马上返回，拍好以后从 Shot 里取。frames: 用几帧深度取中值，越多噪声越小、越慢（每秒 30 帧）。"""
        shot = Shot(self, frames, timeout_s)
        with self._lock:
            self._shots.append(shot)
        return shot

    def _compute_board_poly(self, intr: dict[str, Any]) -> np.ndarray:
        T = self.cfg.T_left_from_cam("cam_high")
        bx0, bx1 = self.cfg.board["x_range_m"]
        by0, by1 = self.cfg.board["y_range_m"]
        corners = apply(self.cfg.T_left_board, np.array([[bx0, by0, 0], [bx1, by0, 0], [bx1, by1, 0], [bx0, by1, 0]], dtype=np.float64))
        p_cam = (corners - T[:3, 3]) @ T[:3, :3]
        u = p_cam[:, 0] / p_cam[:, 2] * intr["fx"] + intr["cx"]
        v = p_cam[:, 1] / p_cam[:, 2] * intr["fy"] + intr["cy"]
        return np.round(np.column_stack([u, v])).astype(np.int32)

    def _run(self, cam: str) -> None:
        import pyrealsense2 as rs

        serial = self.cfg.cam_serial(cam)
        while not self._closing.is_set():
            pipe, rs_cfg = rs.pipeline(), rs.config()
            try:
                rs_cfg.enable_device(serial)
                rs_cfg.enable_stream(rs.stream.color, FRAME_SIZE[0], FRAME_SIZE[1], rs.format.bgr8, FPS)
                rs_cfg.enable_stream(rs.stream.depth, FRAME_SIZE[0], FRAME_SIZE[1], rs.format.z16, FPS)
                profile = pipe.start(rs_cfg)
            except Exception as exc:
                with self._lock:
                    self._open.discard(cam)
                    self._errors[cam] = str(exc)
                self._closing.wait(2.0)
                continue

            try:
                i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                intr = {"serial": serial, "fx": float(i.fx), "fy": float(i.fy), "cx": float(i.ppx), "cy": float(i.ppy)}
                scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
                align = rs.align(rs.stream.color)
                lens, factory = self.cfg.lens(cam), (intr["fx"], intr["fy"], intr["cx"], intr["cy"])
                with self._lock:
                    self._intrinsics[cam] = (intr, scale)
                    self._errors[cam] = ""
                    self._open.add(cam)
                    if cam == "cam_high":
                        self._board_poly_high = self._compute_board_poly(intr)

                last_enc = 0.0
                while not self._closing.is_set():
                    frames = pipe.wait_for_frames(3000)
                    with self._lock:
                        shots = list(self._shots)
                    if shots:
                        stamp = _exposed_at(rs, frames)
                        shots = [x for x in shots if x.wants(cam, stamp)]
                    if shots:
                        both = align.process(frames)
                        df, cf = both.get_depth_frame(), both.get_color_frame()
                        if df and cf:
                            depth, color = np.asanyarray(df.get_data()).copy(), np.asanyarray(cf.get_data()).copy()
                            for x in shots:
                                x.add(cam, depth, color)
                    now = time.monotonic()
                    if now - last_enc >= 0.08:  # ~12 FPS 网页预览
                        cf = frames.get_color_frame()
                        if cf:
                            bgr = lens.rectify(np.asanyarray(cf.get_data()), factory, interp=cv2.INTER_LINEAR)
                            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
                            if ok:
                                raw_jpg = buf.tobytes()
                                roi_jpg = None
                                if cam == "cam_high" and self._board_poly_high is not None:
                                    vis = bgr.copy()
                                    cv2.polylines(vis, [self._board_poly_high], True, (0, 225, 255), 2)
                                    p0 = self._board_poly_high[0]
                                    cv2.putText(vis, "Yellow Board ROI", (max(6, p0[0] - 80), max(22, p0[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 225, 255), 2)
                                    ok2, buf2 = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 78])
                                    if ok2:
                                        roi_jpg = buf2.tobytes()
                                with self._lock:
                                    self._jpegs[cam] = raw_jpg
                                    if roi_jpg is not None:
                                        self._jpegs_roi[cam] = roi_jpg
                            last_enc = now
            except Exception as exc:
                with self._lock:
                    self._open.discard(cam)
                    self._errors[cam] = str(exc)
                self._closing.wait(1.0)
            finally:
                with self._lock:
                    self._open.discard(cam)
                try:
                    pipe.stop()
                except Exception:
                    pass
