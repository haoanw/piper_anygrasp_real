"""常驻双 RealSense D435（cam_high + cam_low）后台采图服务：支持低延迟 MJPEG 预览与按需瞬时对齐 RGB-D 抓拍。"""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np

from ..cameras import CameraView, FPS, FRAME_SIZE, TOP_CAMERAS
from ..config import BenchConfig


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
        self._wanted: dict[str, dict[str, Any]] = {}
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

    def latest_jpeg(self, cam: str, overlay_roi: bool = True) -> bytes | None:
        with self._lock:
            if overlay_roi and cam == "cam_high" and cam in self._jpegs_roi:
                return self._jpegs_roi[cam]
            return self._jpegs.get(cam)

    def capture_views(self, num_depth_frames: int = 7, timeout_s: float = 6.0) -> dict[str, CameraView]:
        """从常驻管道瞬时抓取对齐 RGB-D（多帧中值降噪）。"""
        jobs: dict[str, dict[str, Any]] = {}
        with self._lock:
            missing = [c for c in TOP_CAMERAS if c not in self._open]
            if missing:
                errs = "; ".join(f"{c}: {self._errors.get(c, '未就绪')}" for c in missing)
                raise RuntimeError(f"相机未就绪（{', '.join(missing)}）：{errs}")
            for cam in TOP_CAMERAS:
                job = {"n": max(1, int(num_depth_frames)), "depths": [], "color": None, "done": threading.Event()}
                jobs[cam] = job
                self._wanted[cam] = job

        views: dict[str, CameraView] = {}
        try:
            for cam, job in jobs.items():
                if not job["done"].wait(timeout_s):
                    raise RuntimeError(f"等待相机 {cam} 对齐 RGB-D 帧超时（{timeout_s:.1f}s）")
                with self._lock:
                    intr, scale = self._intrinsics[cam]
                stack = np.stack(job["depths"], axis=0).astype(np.float32) * float(scale)
                stack[(stack <= 0.12) | (stack >= 1.60)] = np.nan
                with np.errstate(all="ignore"):
                    depth_m = np.nanmedian(stack, axis=0).astype(np.float32)
                views[cam] = CameraView(
                    name=cam,
                    serial=intr["serial"],
                    rgb_bgr=job["color"],
                    depth_m=depth_m,
                    fx=float(intr["fx"]),
                    fy=float(intr["fy"]),
                    cx=float(intr["cx"]),
                    cy=float(intr["cy"]),
                    T_left_cam=self.cfg.T_left_from_cam(cam),
                )
            return views
        finally:
            with self._lock:
                for cam in TOP_CAMERAS:
                    if self._wanted.get(cam) is jobs.get(cam):
                        self._wanted.pop(cam, None)

    def _compute_board_poly(self, intr: dict[str, Any]) -> np.ndarray:
        T = self.cfg.T_left_from_cam("cam_high")
        bx0, bx1 = self.cfg.board["x_range_m"]
        by0, by1 = self.cfg.board["y_range_m"]
        bz = float(self.cfg.board["surface_z_m"])
        corners = np.array([[bx0, by0, bz], [bx1, by0, bz], [bx1, by1, bz], [bx0, by1, bz]], dtype=np.float64)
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
                        job = self._wanted.get(cam)
                    if job is not None and not job["done"].is_set():
                        both = align.process(frames)
                        df = both.get_depth_frame()
                        cf = both.get_color_frame()
                        if df and cf:
                            job["depths"].append(np.asanyarray(df.get_data()).copy())
                            if len(job["depths"]) >= job["n"]:
                                job["color"] = np.asanyarray(cf.get_data()).copy()
                                job["done"].set()
                                with self._lock:
                                    if self._wanted.get(cam) is job:
                                        self._wanted.pop(cam, None)
                    now = time.monotonic()
                    if now - last_enc >= 0.08:  # ~12 FPS 网页预览
                        cf = frames.get_color_frame()
                        if cf:
                            bgr = np.asanyarray(cf.get_data())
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
