"""看和想：木板上有什么、谁是谁、下一个抓谁、怎么抓。不碰手臂，也不碰相机。

手臂在动的时候，它在另一个进程里提前算好下一个（见 mind.py）。所以大块的数据都留在这里，来回只传小东西。
算抓法最费时间：几个线程一起算；没挪过的东西，算好的一直留着用；挑好了下一个，就在后台按"它已经拿走了"接着算剩下的。
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .board import Place, find_board, still_there
from .cameras import CameraView
from .changes import BIG_M, BIG_PX, MAX_MOVED_M, NEW_PX, SAME_PX, After, Before
from .collision import CollisionChecker, close_to, one_per_cell
from .config import BenchConfig, apply
from .grasp import Proposals, propose_grasps, solid_of
from .kinematics import PiperKinematics
from .perception import DetectedObject, ScenePerception, patched, perceive_scene, retarget, without
from .planner import FailedGrasp, PickToBasketPlanner, PlannedPickAndPlace, buried, explain_failure
from .segment import check_light, polygon_mask, roi_polygon
from .visualize import render_overview

TRIES_PER_OBJECT = 3
SURE = 0.90                # 划算到这个程度（见 GraspCandidate.worth）就不再比较别的物体，直接抓
WORTH = 0.75               # 指定了顺序时，没这么划算的先放一放：等压着它、挨着它的拿走了，把握就高了
PLAN_S = 6.0               # 一个物体最多花这么久找路线
STILL_LOOKS = 5             # 伸进来的东西连着这么多眼（每眼隔半秒）一动不动，就当它是放下的物体
BARE_M = 0.005             # 比板面高不到这么多，就是空的
HIDDEN = 0.25              # 松手时手臂会挡住物体的这么多，就没法当场确认它动没动
NEARBY_M = 0.10            # 离下一个要抓的物体这么近的东西，也要确认没动过
CLOSE_M = 0.03             # 离刚抓走的物体这么近，就可能被带着动了，得看见了才算没动
FRESH_M = 0.006            # 比认物体的时候高出这么多，就是有东西挪过来了
ARM_DOTS_M = 0.014         # 手臂表面的点大约隔这么远
SOME = 0.40                # 至少看得见这么多，才判断得了动没动
ARM_EDGE_PX = 12           # 轮廓离手臂的边这么近，就可能有一部分被手臂挡着
MOVED_M = 0.02             # 人把物体挪了这么远，以前没抓起来的就不算数了
SAME_COLOR = 40.0          # 主要颜色只差这么点，就算同一种颜色（真实照片里，同一个物体前后两张差 2~15）
PRETEND_M = 0.040          # 空跑时指尖离板面至少这么高
OFTEN = 8                  # 最多连着抓这么多个，就重新认一遍（篮子里的东西也在变多）
HANDS = 4                  # 几个线程一起算抓法
BESIDE_M = 0.05            # 离得这么近的东西，会影响怎么抓
_new_stamp = itertools.count(1).__next__


@dataclasses.dataclass(eq=False)
class Thing:
    """木板上的一个物体。换了照片也还是同一个编号。"""

    id: int
    obj: DetectedObject
    color: np.ndarray                  # 主要颜色（BGR）
    failed: list[FailedGrasp] = dataclasses.field(default_factory=list)      # 没抓住的抓法，下次先试别的
    tries: int = 0                     # 这一轮没抓起来几次，到了 TRIES_PER_OBJECT 就先跳过；人再点一次，重新数
    gone: bool = False
    sure: bool = True                  # gone 是照片确认过的；False 是当时手臂挡着，只凭手指的读数
    why: str = ""                      # 抓不了的原因；空的就是能抓
    part_of: int | None = None         # 原来和这个编号看成一个，现在分开了
    cut: bool = False                  # 拍照时手臂挨着它，可能挡住了一部分
    also: list[int] = dataclasses.field(default_factory=list)      # 原来只露出几块，被当成了好几个：这些编号其实都是它
    grasps: Proposals | None = None
    stamp: int = dataclasses.field(default_factory=_new_stamp)     # 挪了地方、变了样子就换一个新的
    known: dict[frozenset[int], Future] = dataclasses.field(default_factory=dict)      # 旁边有哪些东西（stamp）→ 那时候的抓法，可能还在后台算
    moved: bool = False                # 松手时看到它被碰动了：重新认过以前，先抓别的

    @functools.cached_property
    def dots(self) -> np.ndarray:
        """稀疏一些的点云，量它离别的东西多远用。"""
        return self.obj.points[one_per_cell(self.obj.points, 0.006)]

    @property
    def name(self) -> str:
        x, y = (self.obj.high - self.obj.low)[:2] * 1000.0
        return f"{color_name(self.color)}物体 {x:.0f}×{y:.0f}×{self.obj.height_m * 1000:.0f}mm"

    @property
    def note(self) -> str:
        """能抓，但这一轮试够了，先跳过的：说清楚。"""
        return f"试了 {self.tries} 次没抓起来" + _cut_hint(self.obj) if self.tries >= TRIES_PER_OBJECT else ""


@dataclasses.dataclass
class Stage:
    """认完一张照片的结果：木板上有哪些物体。"""

    number: int                        # 第几次认的
    objects: list[dict[str, Any]]      # id、name、outline、at、mm、state、why、note、part_of、also
    info: dict[str, Any]               # 给网页看的数
    fate: str = ""                     # 刚抓过的那个：gone 不在了 | part 拿走了一部分 | left 还在 | new 没夹住，木板上又多出了好几个认不准的，其中一个多半就是它
    back: list[int] = dataclasses.field(default_factory=list)      # 以为拿走了、其实还在的
    hidden: float = 0.0                # 拍照时手臂挡住了木板的多少（0 到 1）：挡着的地方有没有东西，不知道
    seen_from: np.ndarray | None = None      # 拍照时手臂的关节角
    missing: list[int] = dataclasses.field(default_factory=list)   # 没抓走，却不在木板上了的
    board: tuple[float, float, float] = (0.0, 0.0, 0.0)            # 木板比标定时挪了多少：dx、dy（米）、转角（弧度）

    def renumber(self, ids: list[int]) -> list[int]:
        """手臂挡着时被看成好几块的，换成现在的编号，顺序不变。"""
        now = {i: o["id"] for o in self.objects for i in o["also"]}
        return list(dict.fromkeys(now.get(i, i) for i in ids))


@dataclasses.dataclass
class Next:
    """下一个抓谁、怎么抓。plan 是 None 就是没有能抓的了。"""

    id: int | None
    name: str
    plan: PlannedPickAndPlace | None
    why: dict[int, str]                # 抓不了的物体，各是为什么
    notes: dict[int, str]              # 这一轮试够了、先跳过的
    text: str
    summary: dict[str, Any]
    others: list[int] = dataclasses.field(default_factory=list)    # 挨在一起、这次一起抓的另外几个


@dataclasses.dataclass
class Glance:
    """松手时拍的一张，和认物体的那张比。ok 就可以接着抓下一个。"""

    ok: bool
    gone: bool                         # 刚抓的已经不在原处
    why: str = ""                      # 有什么变了；ok 也可能有，只是不碍着下一个
    shift_m: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(3))      # 下一个物体挪了多少（left_base）
    hand: bool = False                 # 有又高又大的东西伸进来了，多半是人手


def _cut_hint(o: DetectedObject) -> str:
    return "。它有一部分在相机画面外，往木板中间挪一挪就好抓了" if o.cut_off else ""


def color_name(bgr: np.ndarray) -> str:
    h, s, v = (int(x) for x in cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0])
    if v < 60:
        return "黑色"
    if s < 45:
        return "白色" if v > 170 else "灰色"
    if h < 22 and v < 150:
        return "棕色"
    for top, name in ((8, "红色"), (22, "橙色"), (34, "黄色"), (85, "绿色"), (130, "蓝色"), (160, "紫色")):
        if h < top:
            return name
    return "红色"


def _sizes(o: DetectedObject) -> np.ndarray:
    return np.sort(o.high - np.array([o.low[0], o.low[1], 0.0]))


def _same_size(a: DetectedObject, b: DetectedObject) -> bool:
    """三个方向的尺寸从小到大对得上（倒下、转了方向也算同一个）。"""
    x, y = _sizes(a), _sizes(b)
    return bool(np.all(np.abs(x - y) <= 0.012 + 0.30 * np.maximum(x, y)))


def _could_be(a: DetectedObject, b: DetectedObject) -> bool:
    """b 会不会是 a 倒了、翻了身，或者多露出、少露出一块：最薄的那边不会差太多，也不会突然长出一大截。"""
    x, y = _sizes(a), _sizes(b)
    return bool(y[0] >= 0.25 * x[0] - 0.002 and y[2] <= 1.5 * x[2] + 0.015)


def _apart(a: DetectedObject, b: DetectedObject) -> float:
    return float(np.linalg.norm(((a.low + a.high) / 2.0 - (b.low + b.high) / 2.0)[:2]))


def _covers(a: DetectedObject, b: DetectedObject) -> float:
    """b 原来占的地方，有多少现在被 a 占着。"""
    return float((a.mask_high & b.mask_high).sum() / max(int(b.mask_high.sum()), 1))


def _unmoved(now: After, a: DetectedObject, b: DetectedObject, others: list[DetectedObject]) -> bool:
    """换了一张照片（now），a 还在原来的地方没动，认出来的 b 也还是那一块：以前算好的抓法还能用。"""
    if min(_covers(a, b), _covers(b, a)) < 0.85:
        return False
    look = now.look(a.mask_high, np.logical_or.reduce([o.mask_high for o in others if o is not a] or [np.zeros_like(a.mask_high)]))
    return look.same and look.seen > 0.9 and float(np.hypot(*look.shift_px)) < SAME_PX


def _beside(a: Thing, b: Thing) -> bool:
    return _gap(a.obj, b.obj) < BESIDE_M and float(cKDTree(a.dots).query(b.dots, distance_upper_bound=BESIDE_M)[0].min()) < BESIDE_M


def _sure(got: Proposals) -> bool:
    return bool(got.candidates) and got.candidates[0].worth >= SURE


def _work(cfg: BenchConfig, kin: PiperKinematics, scene: Future, obj: DetectedObject) -> Proposals:
    """scene 里的 obj 怎么抓。上面压着东西的不用算，反正抬不起来。"""
    target = retarget(cfg, scene.result(), obj)
    solid = solid_of(cfg, target, obj)
    body = apply(cfg.T_left_board, solid.V)
    if buried(cfg, target.obstacle_points_left, body):
        return Proposals([], body, "上面压着别的东西，先抓上面的")
    return propose_grasps(cfg, kin, target, obj, solid=solid)


def _taken_away(cfg: BenchConfig, scene: ScenePerception, obj: DetectedObject) -> ScenePerception:
    scene = without(cfg, scene, obj)
    scene.solid(cfg)                    # 后面几个线程都要用，先算好
    return scene


def _joined(things: list[Thing], gap_m: float = 0.015) -> list[list[Thing]]:
    """挨得很近的物体分成堆：可能本来就是一个东西被看成了几块，也可能是靠得太紧、单独伸不进手指。"""
    groups: list[list[Thing]] = []
    for t in things:
        tree = cKDTree(t.obj.points)
        near = [g for g in groups if any(tree.query(p.obj.points, distance_upper_bound=gap_m)[0].min() < gap_m for p in g)]
        groups = [g for g in groups if not any(g is n for n in near)] + [[t, *(p for g in near for p in g)]]
    return [g for g in groups if len(g) > 1]


def _as_one(group: list[Thing]) -> DetectedObject:
    """把一堆并成一个整体来抓。"""
    g = [t.obj for t in group]
    hid = [p.hidden for p in g if p.hidden is not None]
    x1, y1, x2, y2 = np.array([p.bbox_high for p in g]).T
    return dataclasses.replace(
        g[0], label="+".join(p.label for p in g), points=np.vstack([p.points for p in g]), surface=np.vstack([p.surface if p.surface is not None else p.points for p in g]),
        hidden=np.vstack(hid) if hid else None, mask_high=np.logical_or.reduce([p.mask_high for p in g]), bbox_high=(int(x1.min()), int(y1.min()), int(x2.max()), int(y2.max())),
    )


def _outline(mask: np.ndarray) -> tuple[list[list[int]], list[int]]:
    """(轮廓, 离边缘最远的一点)，网页上画圈、写编号用。"""
    m = mask.astype(np.uint8)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len, default=np.zeros((0, 1, 2), int))
    if not len(c):
        return [], [0, 0]
    d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)
    y, x = np.unravel_index(d.argmax(), d.shape)
    return cv2.approxPolyDP(c, 1.2, True)[:, 0].tolist(), [int(x) - 1, int(y) - 1]


class Brain:
    def __init__(self, cfg: BenchConfig) -> None:
        self.cfg = cfg = dataclasses.replace(cfg)    # 自己留一份：木板挪了地方，改的是这份
        self.place = Place()                         # 木板比标定时挪了多少
        self._pads: Place | None = None              # 上次照着圆钉量到的，木板没动就不用再找
        self.kin = PiperKinematics(cfg.left_arm)
        self.checker = CollisionChecker(cfg, self.kin)
        self.planner = PickToBasketPlanner(cfg, self.kin, self.checker)
        self.number, self._ids = 0, 0
        self.things: list[Thing] = []
        self.unseen: list[Thing] = []                # 没抓走，却不见了的
        self.pretend = False                         # 正在空跑：要抓的是假想的盒子
        self.scene: ScenePerception | None = None        # 拿走的物体已经去掉了
        self.before: Before | None = None
        self.views: dict[str, CameraView] = {}
        self._ahead: list[tuple[ScenePerception, DetectedObject, Future]] = []      # (场景, 拿走的物体, 拿走以后的场景)
        self._crew = ThreadPoolExecutor(HANDS, thread_name_prefix="grasps")
        self._taken = 0                                   # 上次认完以后拿走了几个
        self._tall: np.ndarray | None = None              # 上一眼看到有东西伸进来时的高度，比一比就知道它动不动
        self._coming: tuple[PlannedPickAndPlace, int] | None = None      # 提前算好的下一个怎么抓、是谁：松手时那一眼要看它还在不在、动没动，路上有没有多出东西
        self._still = 0                                   # 它连着几眼没动了

    def warm_up(self) -> bool:
        """把模型读进来，第一次认物体就不用等。"""
        from .grasp_net import grasp_net
        from .segment import warm_up_sam

        net = grasp_net()
        if net is not None:
            net._torch                                    # noqa: B018 - 读进显存
        return warm_up_sam()

    # ---------------------------------------------------------------- 认物体
    def see(self, views: dict[str, CameraView], q: np.ndarray, opening_m: float, *, prompt: str = "", use_sam: bool = True, tried: tuple[int, bool | None] | None = None, idle: bool = False, at_basket: bool = False) -> Stage:
        """认一遍木板上的全部物体，和原来的对上号。画面不可靠时抛 SensingError。

        at_basket: 手臂还停在竹篮上方，没有转开。竹篮和被手臂挡住的地方沿用上一次看到的。
        tried: 刚抓过的 (编号, 手指的读数是不是一直说夹着东西；None 是手指合得太拢，读数分不出来)。idle: 不在抓的时候看的，东西挪了地方就是人挪的。
        """
        t0, self.pretend = time.monotonic(), False
        self._drop_jobs()
        moved = self._find_board(views["cam_high"], q, opening_m)
        old = self.scene if at_basket else None
        if old is not None and moved is not None and old.space is not None:
            old = dataclasses.replace(old, space=old.space.moved(moved))
        scene = perceive_scene(self.cfg, views, self.checker, q, opening_m, prompt=prompt, use_sam=use_sam, basket=old.basket if old is not None else None)
        if old is not None:
            scene = patched(self.cfg, scene, old)
        self.number += 1
        self.scene, self.views, self._ahead, self._taken = scene, views, [], 0
        view = scene.views_board["cam_high"]
        now = self.before.after(view, scene.robot_mask_high) if self.before is not None and moved is None and any(t.known for t in self.things) else None
        self.before = Before(view, scene.board_fits["cam_high"], scene.robot_mask_high)
        return self._stage(q, t0, *self._who_is_who([*scene.objects, *scene.skipped], tried, idle, now), prompt)

    def _find_board(self, view: CameraView, q: np.ndarray, opening_m: float) -> np.ndarray | None:
        """木板在桌上可以挪动，先看它现在在哪。挪了就返回旧的木板坐标系到新的变换；差得不多、或者看不清，就还按原来的，返回 None。"""
        T = np.linalg.inv(self.cfg.T_left_nominal)
        view = dataclasses.replace(view, T_left_cam=T @ view.T_left_cam)
        if self._pads is not None and still_there(view, self._pads, self.cfg):
            return None
        pts, _ = view.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
        pts = pts[np.abs(pts[:, 2]) < 0.06][::2]
        seen = find_board(view, pts[~close_to(apply(T, self.checker.all_arm_cloud(q, opening_m)), pts, 0.04)], self.cfg)
        self._pads = seen if seen is not None and seen.exact else None
        if seen is None or seen.near(self.place):
            return None
        before, self.place = self.cfg.T_left_board, Place() if seen.near(Place()) else seen
        self.cfg.place_board(self.place.dx, self.place.dy, self.place.turn)
        return self.cfg.T_board_left @ before

    def imagine(self, views: dict[str, CameraView], q: np.ndarray, opening_m: float, boxes: list[tuple[float, ...]]) -> Stage:
        """空跑用：要抓的换成假想的盒子（木板坐标 x、y、朝向、长、宽、高），避障还是按真的点云。黑着灯也行。"""
        t0, self.pretend = time.monotonic(), True
        self._drop_jobs()
        self.scene = scene = perceive_scene(self.cfg, views, self.checker, q, opening_m, use_sam=False, dark=True)
        self.number += 1
        self.views, self._ahead, self._taken, self.unseen = views, [], 0, []
        view = scene.views_board["cam_high"]
        self.before = Before(view, scene.board_fits["cam_high"], scene.robot_mask_high)
        self.things = []
        for x, y, turn, *size in boxes:
            self._ids += 1
            self.things.append(Thing(self._ids, _box(self.cfg, view, self._ids, (x, y), turn, size), np.array([60.0, 60.0, 60.0])))
        return self._stage(q, t0, "", [], [])

    def _stage(self, q: np.ndarray, t0: float, fate: str, back: list[int], missing: list[int], prompt: str = "") -> Stage:
        scene = self.scene
        if prompt:
            want = scene.selected if scene.prompt_found else None
            for t in self.things:
                if t.obj is not want and not t.why:
                    t.why = f"不是「{prompt}」"
        b = scene.basket
        info = {
            "num_objects": len(scene.objects),
            "objects": [{"id": t.id, "label": t.name, "height_cm": round(t.obj.height_m * 100.0, 1), "centroid_m": [round(float(v), 3) for v in t.obj.centroid_left]} for t in self.things if t.obj.graspable],
            "skipped": [{"label": t.name, "reason": t.obj.reason} for t in self.things if not t.obj.graspable],
            "basket_rim_cm": round(b.rim_z_m * 100.0, 1), "basket_handle_cm": round(b.handle_max_z_m * 100.0, 1), "basket_found": b.found, "basket_outline": self._basket_outline(scene),
            "basket_xy_m": [round(float(v), 3) for v in b.center_xy_m], "seconds": round(time.monotonic() - t0, 2),
        }
        board = polygon_mask(scene.robot_mask_high.shape, roi_polygon(scene.views_board["cam_high"], self.cfg, 0.0))
        hidden = float((scene.robot_mask_high & board).sum() / max(int(board.sum()), 1))
        return Stage(self.number, self.listed(), info, fate, back, hidden, np.array(q), missing, (self.place.dx, self.place.dy, self.place.turn))

    def _basket_outline(self, scene: ScenePerception) -> list[list[int]] | None:
        """竹篮连提手在俯视画面里的轮廓，网页上照它把竹篮抠出来。"""
        b, a = scene.basket, np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        if not b.found:
            return None
        rim = np.column_stack([b.center_xy_m + (b.radius_m + 0.012) * np.column_stack([np.cos(a), np.sin(a)]), np.full(len(a), b.rim_z_m)])
        view = scene.views_board["cam_high"]
        uv = view.project(apply(self.cfg.T_board_left, np.vstack([rim, b.handle_points_left[::5]])))
        h, w = view.depth_m.shape
        return cv2.convexHull(np.round(np.clip(uv, 0, [w, h])).astype(np.int32))[:, 0].tolist()

    def listed(self) -> list[dict[str, Any]]:
        out = []
        for t in self.things:
            outline, at = _outline(t.obj.mask_high)
            out.append({
                "id": t.id, "name": t.name, "outline": outline, "at": at, "mm": [round(float(v) * 1000) for v in [*(t.obj.high - t.obj.low)[:2], t.obj.height_m]],
                "state": "done" if t.gone else "cant" if t.why else "free", "why": t.why, "note": t.note, "part_of": t.part_of, "also": t.also,
            })
        return out

    def _who_is_who(self, found: list[DetectedObject], tried: tuple[int, bool | None] | None, idle: bool = False, now: After | None = None) -> tuple[str, list[int], list[int]]:
        """给新照片里的物体对上原来的编号。返回 (刚抓过的那个怎么样了, 以为拿走了其实还在的, 没抓走却不见了的)。now: 新照片和上一张比，没给就当都动过。"""
        rgb = self.scene.views_board["cam_high"].rgb_bgr
        color = {id(o): np.median(rgb[o.mask_high], axis=0) if o.mask_high.any() else np.zeros(3) for o in found}
        edge = np.ones((2 * ARM_EDGE_PX + 1,) * 2, np.uint8)
        arm = cv2.dilate(self.scene.robot_mask_high.astype(np.uint8), edge) > 0
        cut = {id(o): bool((o.mask_high & arm).any()) for o in found}
        old = [t for t in self.things if not t.gone]
        last = next((t for t in old if tried is not None and t.id == tried[0]), None)
        rest, away, kept, back = [t for t in old if t is not last], list(self.unseen), [], []

        def keep(t: Thing, o: DetectedObject) -> None:
            found.remove(o)
            back.extend([t.id] if t.gone else [])
            if idle and _apart(t.obj, o) > MOVED_M:
                t = dataclasses.replace(t, failed=[], tries=0)
            same = now is not None and t.known and _unmoved(now, t.obj, o, [x.obj for x in self.things])
            fresh = {} if same else {"stamp": _new_stamp(), "known": {}}
            kept.append(dataclasses.replace(t, obj=o, color=color[id(o)], gone=False, sure=True, why="", part_of=None, cut=cut[id(o)], also=[], grasps=None, moved=False, **fresh))

        def pair(things: list[Thing], fits) -> None:
            """一对一配起来，fits(物体, 新照片里的) 越小越像，None 是不可能。"""
            if not things or not found:
                return
            cost = np.array([[1e6 if (c := fits(t, o)) is None else c for o in found] for t in things])
            for t, o in [(things[i], found[j]) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e6]:
                keep(t, o)
                for pool in (rest, away):
                    if t in pool:
                        pool.remove(t)

        looks = lambda t, o: float(np.linalg.norm(t.color - color[id(o)]))        # noqa: E731
        # 先认没动过的，再认被碰动了的
        here = lambda t, o: _apart(t.obj, o) + looks(t, o) / 5000 if _apart(t.obj, o) < 0.025 and (_same_size(t.obj, o) or min(_covers(o, t.obj), _covers(t.obj, o)) > 0.6) else None        # noqa: E731
        pair(list(rest), here)
        pair([t for t in self.things if t.gone and not t.sure and t is not last], here)
        pair(list(away), here)
        # 上次只认出一部分（手臂挡着，或者轮廓没圈全）：大小、中心都不一样了，看原来那块现在是不是它身上的
        shows = lambda t, o: max(_covers(o, t.obj), _covers(t.obj, o) if cut[id(o)] else 0.0)        # noqa: E731
        enough = lambda t, o: 0.5 if t.cut or cut[id(o)] else 0.7        # noqa: E731
        pair(list(rest), lambda t, o: 1.0 - shows(t, o) if shows(t, o) > enough(t, o) else None)
        for t in list(rest):
            whole = next((x for x in kept if _covers(x.obj, t.obj) > (0.5 if t.cut else 0.7)), None)
            if whole is not None:
                whole.also.append(t.id)
                rest.remove(t)
        pair([*rest, *away], lambda t, o: _apart(t.obj, o) + looks(t, o) / 500 if _apart(t.obj, o) < 0.15 and _same_size(t.obj, o) and looks(t, o) < 60 else None)
        if last is None or tried[1]:               # 堆在一起时，抓走一个，旁边的会翻个身、多露出一块，大小对不上了：离得不远、颜色一样就算
            pair([*rest, *away], lambda t, o: _apart(t.obj, o) + looks(t, o) / 400 if _apart(t.obj, o) < 0.08 and _could_be(t.obj, o) and looks(t, o) < SAME_COLOR else None)

        fate = "gone"
        if last is not None:
            reach = float(np.linalg.norm((last.obj.high - last.obj.low)[:2])) / 2.0 + 0.04
            area = lambda o: float(np.prod((o.high - o.low)[:2]))        # noqa: E731
            here = [o for o in found if _covers(o, last.obj) > 0.25 and (tried[1] or _could_be(last.obj, o))]
            alike = [o for o in found if _same_size(last.obj, o) and looks(last, o) < 60]
            if tried[1] or (tried[1] is None and not alike):           # 一直夹着，或者分不出来、但别处没有和它一样的：只看原来的地方空了没有
                same = [o for o in here if _covers(o, last.obj) > 0.6 and _same_size(last.obj, o)]
                fate = "left" if same else "part" if here else "gone"
                again = max(same or here, key=lambda o: _covers(o, last.obj), default=None)
            else:                  # 没夹住：可能倒了、滚开了，找大小一样的，或者原地附近多出来的；滚到画面边上只露出一块的，大小对不上，看颜色
                near = [o for o in found if _could_be(last.obj, o)]
                same = alike or here or [o for o in near if _apart(last.obj, o) < reach and area(o) > 0.2 * area(last.obj)] or [o for o in near if looks(last, o) < SAME_COLOR]
                again = min(same, key=lambda o: _apart(last.obj, o), default=None)
                if again is None:      # 滑下来压在别的物体上，会被当成那一个。看大小更像谁；被压住的先记着，露出来了再认
                    was, off = {t.id: t for t in old}, lambda a, b: float(np.abs(_sizes(a) - _sizes(b)).sum())
                    t = next((t for t in kept if t.id in was and _same_size(last.obj, t.obj) and looks(last, t.obj) < 60 and off(was[t.id].obj, t.obj) > off(last.obj, t.obj) + 0.03), None)
                    if t is not None:
                        again = t.obj
                        kept.remove(t)
                        found.append(again)
                        rest.append(was[t.id])
                new = [o for o in near if (_sizes(o) <= 0.012 + 1.3 * _sizes(last.obj)).all()]
                if again is None and len(new) == 1:        # 样子变了，可是只多出来这一个，就是它
                    again = new[0]
                whole = next((x for x in kept if _covers(x.obj, last.obj) > 0.5), None) if again is None and not new else None
                if whole is not None:                      # 滚到别的东西边上，看成一整个了：抓那一整个
                    whole.also.append(last.id)
                fate = "left" if again is not None or whole is not None else "new" if new else "gone"
            if again is not None:
                if fate == "part":
                    last.failed, last.tries = [], 0
                keep(last, again)
            elif fate == "gone" and tried[1] is False:
                rest.append(last)

        # 没抓走却找不到的先记着：下次又看见了，还是原来的编号。被手臂挡着、被别的东西压着的，不算不见了
        self.unseen = [] if idle else [*away, *rest]
        shut = lambda t: any(_covers(o, t.obj) > 0.5 for o in [*found, *(x.obj for x in kept)]) or (self.scene.robot_mask_high & t.obj.mask_high).sum() >= HIDDEN * t.obj.mask_high.sum()        # noqa: E731
        missing = [t.id for t in self.unseen if not shut(t)]
        for o in found:
            whole = next((t for t in old if _covers(t.obj, o) > 0.6), None)        # 原来和别的看成了一个，现在分开了
            self._ids += 1
            kept.append(Thing(self._ids, o, color[id(o)], cut=cut[id(o)], part_of=whole.id if whole is not None else None))
        for t in kept:
            if not t.obj.graspable:
                t.why = t.obj.reason
        self.things = sorted(kept, key=lambda t: t.id)
        return fate if last is not None else "", back, missing

    # ---------------------------------------------------------------- 选下一个
    def next(self, start: list[np.ndarray], wanted: list[int] | None = None, leaving: int | None = None) -> Next:
        """下一个抓谁、怎么抓。

        start: 从哪出发（几个点依次经过）。wanted: 只抓这些，按这个顺序；None 是都要。leaving: 正被拿走的那个，按它已经不在了来算。
        """
        self._coming, last = None, next((t for t in self.things if t.id == leaving), None)
        there = [t for t in self.things if not t.gone and t is not last]
        why, notes = {t.id: t.why for t in there if t.why}, {t.id: t.note for t in there if t.note}
        todo = [t for t in there if not t.why and not t.note and not t.moved and (wanted is None or t.id in wanted)]
        if leaving is None or self._taken < OFTEN:
            for things, scene, obj in self._in_turn(last, todo, there, wanted, start, why):
                t1, t = time.monotonic(), things[0]
                failed, target = [f for x in things for f in x.failed], retarget(self.cfg, scene, obj)
                plan, stats = self.planner.plan(target, t.grasps, start, home=self.cfg.left_arm.look, avoid=failed, time_limit_s=PLAN_S)
                if plan is None:
                    if len(things) == 1:
                        why[t.id] = explain_failure(stats) + _cut_hint(t.obj)
                        if leaving is None:
                            t.why = why[t.id]
                    continue
                c, name = plan.candidate, t.name if len(things) == 1 else f"挨在一起的 {len(things)} 个"
                text = f"{name}：预计成功率 {c.score * 100:.0f}%，夹宽 {c.width_m * 1000:.0f}mm，规划 {time.monotonic() - t1:.1f}s"
                if c.stir > 0.3 or c.fall > 0.05:
                    text += f"（可能碰动旁边的 {c.stir * 100:.0f}%，可能有东西掉下去 {c.fall * 100:.0f}%）"
                before = [x for x in todo if wanted is not None and wanted.index(x.id) < wanted.index(t.id)]
                if before:
                    text += f"（排在它前面的 {len(before)} 个现在不好抓，放到后面）"
                summary = {**plan.to_summary(), "object_label": name, "object_id": t.id, "ok": True}
                plan.surroundings = np.vstack([target.obstacle_points_left[::3], t.grasps.body_left[::4]]).astype(np.float32)
                self._coming = (plan, t.id) if leaving is not None else None
                if len(things) == 1:                      # 它多半能拿走：趁手臂在动，把剩下的先算好
                    self._ask(self._after(scene, t), [x for x in todo if x is not t], [x for x in there if x is not t])
                return Next(t.id, name, plan, why, notes, text, summary, [x.id for x in things[1:]])
        return Next(None, "", None, why, notes, "", {"ok": False, "why": [*why.values(), *notes.values()]})

    def _after(self, scene: ScenePerception, t: Thing) -> Future:
        """scene 里的 t 拿走以后的场景。"""
        job = next((f for base, obj, f in self._ahead if base is scene and obj is t.obj), None)
        if job is None:
            job = self._crew.submit(_taken_away, copy.copy(self.cfg), scene, t.obj)
            self._ahead.append((scene, t.obj, job))
        return job

    def _take(self, t: Thing) -> None:
        """t 已经不在木板上了。"""
        self.scene, t.gone = self._after(self.scene, t).result(), True
        self._ahead = [x for x in self._ahead if x[0] is self.scene]
        self._taken += 1

    def _drop_jobs(self) -> None:
        """还没开始算的抓法先不算了。"""
        for t in self.things:
            t.known = {k: job for k, job in t.known.items() if not job.cancel()}

    def _ask(self, scene: Future, todo: list[Thing], there: list[Thing]) -> dict[int, Future]:
        """算 todo 里每个物体的抓法，排在前面的先算。没挪过、旁边也没变的用以前算好的；旁边只是少了东西，原来就很有把握的也不用重算。"""
        self._drop_jobs()
        cfg, jobs = copy.copy(self.cfg), {}
        for t in todo:
            now = frozenset(x.stamp for x in there if x is not t and _beside(x, t))
            if now not in t.known:
                old = next((job for was, job in t.known.items() if now < was and job.done() and _sure(job.result())), None)
                t.known[now] = old or self._crew.submit(_work, cfg, self.kin, scene, t.obj)
            jobs[t.id] = t.known[now]
        return jobs

    def _in_turn(self, last: Thing | None, todo: list[Thing], there: list[Thing], wanted: list[int] | None, start: list[np.ndarray], why: dict[int, str]) -> Iterator[tuple[list[Thing], ScenePerception, DetectedObject]]:
        """按顺序给出要试的物体（算好了抓法）。没把握的都放到后面，最划算的先来：压在上面的、不会带动别人的，自然排在前头。last: 正被拿走的。"""
        def ready(t: Thing, got: Proposals) -> bool:
            if self.pretend:                   # 空跑：手指离木板远一点，别碰到板上的东西
                got = dataclasses.replace(got, candidates=[c for c in got.candidates if float(self.cfg.height_above_board(np.asarray(c.tip_left)[None])[0]) > PRETEND_M])
            t.grasps = got
            if not got.candidates:
                why[t.id] = got.reason + _cut_hint(t.obj)
            return bool(got.candidates)

        if not todo:
            return
        if last is not None:
            later = self._after(self.scene, last)
        else:
            later = Future()
            self.scene.solid(self.cfg)
            later.set_result(self.scene)
        hidden = self._hidden_from(start[0]) if wanted is None and len(start) > 1 else None
        seen = lambda t: hidden is None or float(hidden[t.obj.mask_high].mean()) < HIDDEN        # noqa: E731
        order = sorted(todo, key=(lambda t: (not seen(t), -len(t.obj.points))) if wanted is None else lambda t: wanted.index(t.id))
        jobs, unsure = self._ask(later, order, there), []
        scene = later.result()
        if wanted is None:                     # 已经算好、又有把握的先来，最好的排最前
            good = lambda t: not t.failed and seen(t) and jobs[t.id].done() and _sure(jobs[t.id].result())        # noqa: E731
            order.sort(key=lambda t: -jobs[t.id].result().candidates[0].worth if good(t) else 0.0)
        for t in order:
            if not ready(t, jobs[t.id].result()):
                continue
            if t.grasps.candidates[0].worth >= WORTH if wanted is not None else t.grasps.candidates[0].worth >= SURE and not t.failed and seen(t):
                yield [t], scene, t.obj
            else:
                unsure.append(t)
        less = lambda t: (0.5 if t.failed else 1.0) * (1.0 if seen(t) else 0.8) if wanted is None else 1.0        # noqa: E731
        for t in sorted(unsure, key=lambda t: -max(t.grasps.candidates[0].worth, 0.02) * less(t)):
            yield [t], scene, t.obj
        # 都不行时，把挨在一起的当成一个整体来抓
        for g in _joined(todo):
            whole = _as_one(g)
            if ready(g[0], _work(self.cfg, self.kin, later, whole)):
                yield g, scene, whole

    def _hidden_from(self, q: np.ndarray, opening_m: float = 0.08) -> np.ndarray:
        """手臂在 q 时挡住的像素。"""
        view = self.scene.views_board["cam_high"]
        (H, W), pad = view.depth_m.shape, 40
        p = apply(self.cfg.T_board_left, self.checker.all_arm_cloud(q, opening_m))
        z = (p - view.T_left_cam[:3, 3]) @ view.T_left_cam[:3, 2]
        p, z = p[z > 0.05], z[z > 0.05]
        uv = np.round(view.project(p)).astype(np.int32) + pad
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W + 2 * pad) & (uv[:, 1] >= 0) & (uv[:, 1] < H + 2 * pad)
        m = np.zeros((H + 2 * pad, W + 2 * pad), np.uint8)
        for near, far in ((0.05, 0.22), (0.22, 0.32), (0.32, 0.50), (0.50, 9.0)):       # 离相机越近，点和点之间在画面上隔得越开
            at, one = uv[inside & (z >= near) & (z < far)], np.zeros_like(m)
            one[at[:, 1], at[:, 0]] = 1
            gap = max(13, int(view.fx * ARM_DOTS_M / max(near, 0.15))) | 1
            m |= cv2.morphologyEx(one, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
        return cv2.dilate(m[pad:-pad, pad:-pad], np.ones((9, 9), np.uint8)) > 0

    # ---------------------------------------------------------------- 再看一眼
    def glance(self, view: CameraView, q: np.ndarray, opening_m: float, taken: int | None = None, upcoming: int | None = None, firm: bool = True) -> Glance:
        """不重新认，只和认物体的那张比：taken 是不是已经不在了，upcoming（不给就是提前算好的下一个）和它旁边的东西动没动，有没有多出什么。

        firm: 光凭手指的读数就能肯定夹着它。不能的话，照片得清清楚楚才算抓走了：看得见原来的地方、那里空了、别的都没动。
        """
        last = next((t for t in self.things if t.id == taken and not t.gone), None)
        act = self.pretend and taken is not None     # 照样比一遍，只为了花掉一样的时间
        if not act:
            check_light(view)
        look = self._compare(view, q, opening_m, taken, upcoming)
        if not firm and not act and not (look.ok and not look.why and last is not None and last.sure and last.obj.height_m >= 2 * BARE_M):
            return dataclasses.replace(look, ok=False, gone=False, why=look.why or "照片里看不清原来的地方")
        if last is not None and (look.gone or act):
            self._take(last)
        return look if look.hand or not act else Glance(True, True)

    def _compare(self, view: CameraView, q: np.ndarray, opening_m: float, taken: int | None, upcoming: int | None) -> Glance:
        plan, upcoming = self._coming if upcoming is None and taken is not None and self._coming is not None else (None, upcoming)
        view = dataclasses.replace(view, T_left_cam=self.cfg.T_board_left @ view.T_left_cam)
        now = self.before.after(view, self._hidden_from(q, opening_m))
        there = [t for t in self.things if not t.gone]
        gone_masks = [t.obj.mask_high for t in self.things if t.gone]
        last, up = (next((t for t in there if t.id == i), None) for i in (taken, upcoming))
        board = polygon_mask(view.depth_m.shape, roi_polygon(view, self.cfg, 0.0), roi_polygon(view, self.cfg, 0.10))
        before, self._tall = self._tall, None
        if now.new_things(board, BIG_M) > BIG_PX:
            self._tall = np.nan_to_num(now.rise)
            tall = (self._tall > BIG_M) & board & ~now.hidden
            self._still = self._still + 1 if before is not None and float((np.abs(self._tall - before)[tall] > 0.02).mean()) < 0.05 else 0
            hand = now.reached_into(board) and self._still < STILL_LOOKS
            return Glance(False, False, "有东西伸到木板上方了" if hand else "有物体被碰动了", hand=hand)
        self._still, changed, blind = 0, "", np.zeros((0, 3))          # changed: 变了的。下一个已经定好了怎么抓，就看碍不碍着它；没定好，变了就得重新认
        if last is not None:
            m = last.obj.mask_high & ~now.hidden
            last.sure = bool(m.sum() > 0.4 * last.obj.mask_high.sum())      # 手臂挡住了原来的地方：先信手指的读数，下次认的时候再核对
            if last.sure:
                h, fell = (v[m][np.isfinite(v[m])] for v in (now.height, -now.rise))
                if last.obj.height_m < 2 * BARE_M or len(h) < 0.4 * m.sum():       # 薄的看高度分不清，手臂旁边常常没有深度：看图案
                    others = np.logical_or.reduce([t.obj.mask_high for t in there if t is not last] or [np.zeros_like(m)])
                    if now.still_at(last.obj.mask_high, others):
                        return Glance(False, False, "原来的地方还有东西")
                    if last.obj.height_m >= 2 * BARE_M:      # 下面还有没有东西看不出来：先当它还占着那里
                        changed, blind = "原来的地方没有深度", last.obj.points_left
                elif float((np.abs(h) < max(BARE_M, 0.3 * last.obj.height_m)).mean()) < 0.7:
                    if len(fell) < 0.4 * m.sum() or float((fell > max(BARE_M, 0.3 * float(last.obj.high[2] - last.obj.low[2]))).mean()) < 0.7:
                        return Glance(False, False, "原来的地方还有东西")
                    changed = "下面还有东西"                # 整片都矮下去一截：拿走了，原来压在下面的露了出来
            gone_masks.append(last.obj.mask_high)
            there.remove(last)
        everything = np.logical_or.reduce([t.obj.mask_high for t in self.things] or [np.zeros(view.depth_m.shape, bool)])
        extra = now.new_things(board & ~cv2.dilate(everything.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))
        if extra > NEW_PX:
            changed = "木板上多出了东西"
        shift = np.zeros(3)
        near = [t for t in there if up is None or t is up or _gap(t.obj, up.obj) < NEARBY_M]
        for t in sorted(near, key=lambda t: t is not up):
            if changed and plan is None:
                break
            others = np.logical_or.reduce([x.obj.mask_high for x in there if x is not t] + gone_masks + [np.zeros(view.depth_m.shape, bool)])
            look = now.look(t.obj.mask_high, others)
            if look.seen <= (0.75 if t.cut and last is None else SOME):          # 手臂边上只露出一小条的，看不准
                if t is up and last is not None and _gap(t.obj, last.obj) < CLOSE_M:
                    return Glance(False, True, "手臂挡住了下一个物体")
                continue                             # 看不见，但离刚抓的那个远，不会被碰到
            px = float(np.hypot(*look.shift_px))
            if not look.same or (px > SAME_PX * 2 and t is not up):
                t.moved, changed = plan is not None, "有物体被碰动了"
                if t is up:
                    return Glance(False, True, changed)
            elif t is up and px > SAME_PX:
                shift = self._on_board(view, t, look.shift_px)
                if float(np.linalg.norm(shift)) > MAX_MOVED_M / 2:
                    return Glance(False, True, "下一个物体被碰动了")
        if changed and (plan is None or not self.planner.still_free(plan, np.vstack([blind, self._fresh(view, now, gone_masks, board)]))):
            return Glance(False, True, changed)
        return Glance(True, True, changed, shift_m=shift)

    def _fresh(self, view: CameraView, now: After, gone_masks: list[np.ndarray], board: np.ndarray) -> np.ndarray:
        """认物体的那张照片里没有、现在冒出来的点（left_base）：挪过来的、多出来的，还有原来压在下面、这会儿露出来的。"""
        under = np.logical_or.reduce(gone_masks) & (now.height > BARE_M + 0.003)
        new = cv2.morphologyEx((((now.rise > FRESH_M) | under) & board & ~now.hidden).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        ys, xs = np.nonzero(new & np.isfinite(view.depth_m))
        z = view.depth_m[ys, xs]
        p = np.column_stack([(xs - view.cx) * z / view.fx, (ys - view.cy) * z / view.fy, z])
        p = p[one_per_cell(p, 0.004)] if len(p) else p
        return apply(self.cfg.T_left_board @ view.T_left_cam, p)

    def _on_board(self, view: CameraView, t: Thing, px: np.ndarray) -> np.ndarray:
        """图上挪了 px 像素，在 left_base 里是水平方向的多少米（按物体顶面的高度算）。"""
        def at(u: float, v: float) -> np.ndarray:
            ray = view.T_left_cam[:3, :3] @ [(u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0]
            o = view.T_left_cam[:3, 3]
            return o + ray * (t.obj.height_m - o[2]) / ray[2]

        ys, xs = np.nonzero(t.obj.mask_high)
        c = np.array([xs.mean(), ys.mean()])
        return self.cfg.T_left_board[:3, :3] @ (at(*(c + px)) - at(*c))

    # ---------------------------------------------------------------- 记事
    def again(self) -> None:
        """人又点了一次开始：上一轮试够了、跳过的，重新给它机会。没抓住的抓法还记着，先试别的。"""
        self.unseen = []
        for t in self.things:
            t.tries = 0

    def missed(self, number: int, plan: PlannedPickAndPlace) -> int:
        """编号 number 的物体这样抓没抓住，记下来，下次换一种。返回这一轮已经试过几次。"""
        t = next((t for t in self.things if t.id == number), None)
        if t is None:
            return 0
        t.failed.append(FailedGrasp.of(plan))
        t.tries += 1
        return t.tries

    def draw(self, plan: PlannedPickAndPlace | None, out: Path, summary: dict[str, Any] | None = None) -> Path:
        """画一张给人看的示意图，连同计划一起存下来。"""
        out.mkdir(parents=True, exist_ok=True)
        (out / "plan_summary.json").write_text(json.dumps(summary or {"ok": plan is not None}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        scene = self.scene if plan is None else dataclasses.replace(self.scene, selected=plan.obj)
        return render_overview(self.cfg, self.views, scene, plan, out / "overview.png")


def _box(cfg: BenchConfig, view: CameraView, number: int, xy: tuple[float, float], turn: float, size: list[float]) -> DetectedObject:
    """木板上一个假想的盒子，点云和照片里的轮廓都照着算出来。"""
    n, half = 14, np.array(size) / 2.0
    grid = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    skin = grid[(np.abs(grid) > 0.999).any(1) & (grid[:, 2] > -0.999)] * half
    c, s = np.cos(turn), np.sin(turn)
    pts = skin @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + [*xy, half[2]]
    mask = polygon_mask(view.depth_m.shape, cv2.convexHull(np.round(view.project(pts)).astype(np.int32))[:, 0])
    ys, xs = np.nonzero(mask)
    return DetectedObject(number, "", 1.0, pts, mask, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), cfg.T_left_board)


def _gap(a: DetectedObject, b: DetectedObject) -> float:
    """两个物体的外框在水平方向上离多远。"""
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(a.low - b.high, b.low - a.high))[:2]))
