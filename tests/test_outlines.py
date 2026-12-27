"""从 SAM 的候选轮廓里挑物体：两种网络一起投票。"""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anygrasp_real import outline_net as O  # noqa: E402


def scene(seed: int = 0) -> tuple:
    """一张 120x160 的假照片：三个方块，其中两个挨着；候选里有每一块、挨着的两块合起来、其中一块的一半。"""
    rng = np.random.default_rng(seed)
    H, W = 120, 160
    boxes = [(20, 50, 20, 60), (50, 80, 20, 60), (30, 90, 90, 130), (20, 80, 20, 60), (20, 50, 20, 40)]
    masks = np.zeros((len(boxes), H, W), bool)
    for m, (a, b, c, d) in zip(masks, boxes):
        m[a:b, c:d] = True
    height = rng.normal(0.0, 0.0005, (H, W)).astype(np.float32)
    lab = np.full((H, W, 3), 150.0, np.float32)
    for m, h, col in zip(masks[:3], (0.03, 0.05, 0.02), ((60, 120, 130), (90, 160, 120), (200, 130, 170))):
        height[m] += h
        lab[m] = col
    lab += rng.normal(0, 2.0, lab.shape).astype(np.float32)
    height[:4] = np.nan
    blocked = np.zeros((H, W), bool)
    blocked[:, 150:] = True
    one = np.ones(len(boxes), np.float32)
    board = np.ones((H, W), bool)
    x = O.describe(masks, 0.95 * one, 0.95 * one, np.tile(np.array([4.0, 6.0, 2.0], np.float32), (len(boxes), 1)), height, lab, blocked, board, np.array([150.0, 150.0, 150.0], np.float32))
    return masks, x, height, np.isfinite(height) & ~blocked, lab


def test_pictures_show_the_shape_the_height_and_the_colour():
    masks, _, height, known, lab = scene()
    pic = O.pictures(masks, height, known, lab)
    assert pic.shape == (5, 7, 48, 48) and pic.dtype == np.int8
    mid = pic[2, :, 20:28, 20:28].astype(float).mean((1, 2)) / 127
    assert mid[0] == pytest.approx(1.0, abs=0.02) and mid[2] == pytest.approx(1.0, abs=0.02)
    assert mid[1] * 0.12 == pytest.approx(0.02, abs=0.002)            # 中间高 2 cm
    assert np.abs(mid[3:6]).max() < 0.05                              # 里面和平均颜色一样
    assert np.abs(pic[2, 3:6, :2]).max() > 60                         # 外面是木板，颜色差得多


def test_pairs_tell_who_is_inside_whom():
    masks, *_ = scene()
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    r = O.pairs(flat.sum(1), flat @ flat.T)
    assert r.shape == (5, 5, 5)
    assert r[0, 3, 0] == pytest.approx(1.0) and r[3, 0, 0] == pytest.approx(0.5)         # 第 0 块全在第 3 块里，第 3 块只有一半在第 0 块里
    assert r[0, 3, 3] > 0 > r[3, 0, 3] and r[0, 2, 0] == 0.0
    assert np.array_equal(r[..., 4], np.eye(5))


@pytest.fixture
def small_net(tmp_path):
    """没训练过的小网络，存成正式的格式。"""
    torch = pytest.importorskip("torch")
    out = {"count": 2}
    for i, color in enumerate((1, 0)):
        torch.manual_seed(i)
        net = O.scene_model(8, 32, 2)
        out |= {f"{i}/size": np.array([8, 32, 2, color]), f"{i}/mid": np.zeros(48, np.float32), f"{i}/scale": np.ones(48, np.float32)}
        out |= {f"{i}/w/{k}": v.numpy() for k, v in net.state_dict().items()}
    np.savez(tmp_path / "scene_net.npz", **out)
    return tmp_path / "scene_net.npz"


def test_the_order_of_the_outlines_does_not_matter(small_net):
    masks, x, height, known, lab = scene()
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    net, order = O.SceneNet(small_net), np.array([3, 0, 4, 2, 1])
    ask = lambda k: net.logit(O.pictures(masks[k], height, known, lab), x[k], flat[k].sum(1), flat[k] @ flat[k].T)          # noqa: E731
    z = ask(np.arange(5))
    assert np.allclose(ask(order), z[order], atol=1e-4)
    alone = net.logit(O.pictures(masks[:1], height, known, lab), x[:1], flat[:1].sum(1), flat[:1] @ flat[:1].T)
    assert abs(alone[0] - z[0]) > 1e-4                                # 旁边有没有别的候选，分数不一样


def test_colour_blind_nets_do_not_see_the_colour(small_net):
    masks, x, height, known, lab = scene()
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    net = O.SceneNet(small_net)
    net.nets = net.nets[1:]
    a, b = (net.logit(O.pictures(masks, height, known, c), x, flat.sum(1), flat @ flat.T) for c in (lab, lab[..., ::-1] * 0.7))
    assert np.allclose(a, b, atol=1e-5)


def test_without_the_scene_weights_the_first_net_decides_alone(monkeypatch):
    masks, x, height, known, lab = scene()
    monkeypatch.setattr(O, "scene_net", lambda: None)
    p, area, inter = O.whole(masks, x, height, known, lab)
    assert np.allclose(p, O.outline_net()(x), atol=1e-5)
    assert area[3] == pytest.approx(area[0] + area[1]) and inter[0, 3] == pytest.approx(area[0])


def test_votes_are_shared_between_the_two_kinds(monkeypatch):
    masks, x, height, known, lab = scene()

    @dataclasses.dataclass
    class Same:
        z: float

        def logit(self, pic, x, area, inter, device):
            return np.full(len(x), self.z)

    monkeypatch.setattr(O, "scene_net", lambda: Same(6.0))
    p, *_ = O.whole(masks, x, height, known, lab)
    want = (1.0 - O.SCENE_SHARE) * O.outline_net().logit(x) + O.SCENE_SHARE * 6.0
    assert np.allclose(np.log(p / (1.0 - p)), want, atol=1e-3)


@pytest.mark.parametrize("trouble", ["full", "broken"])
def test_trouble_on_the_graphics_card_falls_back_to_the_processor(small_net, monkeypatch, trouble):
    torch = pytest.importorskip("torch")
    masks, x, height, known, lab = scene()
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    net, asked = O.SceneNet(small_net), []
    real = net._logit

    def full(pic, x, area, inter, device):
        asked.append(device)
        if device == "cuda":
            raise torch.cuda.OutOfMemoryError("full") if trouble == "full" else RuntimeError("cuDNN error")
        return real(pic, x, area, inter, device)

    monkeypatch.setattr(net, "_logit", full)
    z = net.logit(O.pictures(masks, height, known, lab), x, flat.sum(1), flat @ flat.T, "cuda")
    assert asked == ["cuda", "cpu"] and np.isfinite(z).all()


def test_a_move_that_stops_half_way_does_not_leave_the_nets_in_two_places(small_net, monkeypatch):
    """搬到显卡，搬到第二个网络时显存满了：第一个已经搬走，退回处理器时要把它也搬回来，不然每次认物体都会报错，直到重启。"""
    torch = pytest.importorskip("torch")
    masks, x, height, known, lab = scene()
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    args = O.pictures(masks, height, known, lab), x, flat.sum(1), flat @ flat.T
    net = O.SceneNet(small_net)
    right, last, real = net.logit(*args, "cpu"), net.nets[-1][0], torch.Tensor.to

    def move(module, device):               # 不需要显卡：用 float64 当作“在显卡上”，和 float32 混在一起算就会报错
        if device == "cuda" and module is last:
            raise torch.cuda.OutOfMemoryError("full")
        return module.double() if device == "cuda" else module.float()

    for module, *_ in net.nets:
        monkeypatch.setattr(module, "to", lambda device, module=module: move(module, device))
    monkeypatch.setattr(torch.Tensor, "to", lambda t, *a, **k: t if a and a[0] == "cuda" else real(t, *a, **k))
    assert len(net.nets) > 1
    assert np.allclose(net.logit(*args, "cuda"), right, atol=1e-5)
    assert np.allclose(net.logit(*args, "cpu"), right, atol=1e-5)
