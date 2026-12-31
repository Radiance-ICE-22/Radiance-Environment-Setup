"""8-bit storage of commNet's observation images (figs/svnet_patches.py): training must see the same bits.
Needs the kitchen environment:  source ~/Radiance/figs/figs_env.sh && python -m pytest -q <repo>/figs/tests"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
A = pytest.importorskip("albumentations")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import svnet_patches as sp  # noqa: E402


def images(n, seed=0):
    """Through the same steps as Pilot.process_image."""
    from albumentations.pytorch import ToTensorV2
    tf = A.Compose([A.Resize(256, 256), A.CenterCrop(224, 224), A.Normalize(mean=sp.IMG_MEAN, std=sp.IMG_STD), ToTensorV2()])
    rng = np.random.default_rng(seed)
    return [tf(image=rng.integers(0, 256, (360, 640, 3), dtype=np.uint8))["image"][None] for _ in range(n)]


def test_every_8bit_value_comes_back():
    lut = sp.image_lut()
    x = [{"rgb_image": lut[:, None, :].expand(3, 4, 256)[None].clone()}]
    want = x[0]["rgb_image"].clone()
    assert sp.pack_images(x) == 1 and x[0]["rgb_image"].dtype == torch.uint8
    assert sp.unpack_images(x) == 1 and torch.equal(x[0]["rgb_image"], want)


def test_images_come_back_bit_for_bit_and_files_shrink(tmp_path):
    imgs = images(5)
    x = [{"rgb_image": im.clone(), "feature_vector": torch.rand(1, 8)} for im in imgs]
    keys = [list(s) for s in x]
    torch.save(x, tmp_path / "float.pt")
    assert sp.pack_images(x, batch=2) == 5
    torch.save(x, tmp_path / "u8.pt")
    assert (tmp_path / "u8.pt").stat().st_size < 0.27 * (tmp_path / "float.pt").stat().st_size
    y = torch.load(tmp_path / "u8.pt")
    assert sp.unpack_images(y, batch=2) == 5
    assert [list(s) for s in y] == keys
    assert all(torch.equal(s["rgb_image"], im) and s["rgb_image"].dtype == torch.float32 for s, im in zip(y, imgs))


def test_what_would_not_come_back_is_left_alone():
    im = images(1)[0]
    off = im.clone()
    off[0, 1, 5, 5] += 1e-6 * 8                        # not a normalised 8-bit value
    x = [{"rgb_image": im}, {"rgb_image": off}, {"rgb_image": torch.full_like(im, float("nan"))}, {"dynamics": torch.rand(1, 20, 9)}]
    assert sp.pack_images(x) == 1
    assert x[1]["rgb_image"] is off and x[2]["rgb_image"].dtype == torch.float32 and "rgb_image" not in x[3]
    assert sp.unpack_images(x) == 1 and torch.equal(x[0]["rgb_image"], im)


def test_through_upstreams_save_and_load(tmp_path):
    og = pytest.importorskip("sousvide.synthesize.observation_generator")
    import sousvide.instruct.synthesized_data as sd
    import sousvide.instruct.train_policy as tp
    up_save, up_load = og.save_observations, sd.generate_dataset

    def obs():
        g = torch.Generator().manual_seed(1)
        return [{"Xnn": [{"histNet": {"dynamics": torch.rand(1, 20, 9, generator=g)},
                          "commNet": {"rgb_image": im.clone(), "feature_vector": torch.rand(1, 8, generator=g)}} for im in images(3)],
                 "Ynn": [{"histNet": {"parameters": torch.rand(1, 1, generator=g)},
                          "commNet": {"command": torch.rand(1, 4, generator=g)}} for _ in range(3)]}]
    up_save(str(tmp_path / "before"), "c", "p", obs(), 0)
    sp.install()
    assert og.save_observations is not up_save and tp.generate_dataset is sd.generate_dataset is not up_load
    og.save_observations(str(tmp_path / "after"), "c", "p", obs(), 0)
    for net in ("histNet", "commNet"):
        f, g = (tmp_path / d / "observation_data" / "p" / net / "c" / "observations001.pt" for d in ("before", "after"))
        want = up_load(str(f), torch.device("cpu"))
        for got in (sd.generate_dataset(str(g), torch.device("cpu")), sd.generate_dataset(str(f), torch.device("cpu"))):   # new and old files
            assert len(got) == len(want) == 3
            for (x, y), (x0, y0) in zip([got[i] for i in range(3)], [want[i] for i in range(3)]):
                assert list(x) == list(x0) and all(torch.equal(x[k], x0[k]) for k in x0) and all(torch.equal(y[k], y0[k]) for k in y0)


def test_shrink_converts_existing_files_and_never_a_lossy_one(tmp_path, monkeypatch):
    import os
    import svnet_shrink as sh
    d = tmp_path / "observation_data" / "p" / "commNet" / "c"
    d.mkdir(parents=True)

    def data(imgs):
        return {"Xnn": [{"rgb_image": im, "feature_vector": torch.rand(1, 8)} for im in imgs],
                "Ynn": [{"command": torch.rand(1, 4)} for _ in imgs], "Ndata": len(imgs)}
    good, f = data(images(4)), d / "observations001.pt"
    torch.save(good, f)
    os.utime(f, (1e9, 1e9))
    r = sh.convert(str(f), str(tmp_path))
    assert r["state"] == "converted" and r["images"] == 4 and r["after"] == f.stat().st_size < 0.27 * r["before"]
    assert f.stat().st_mtime == 1e9 and [p.name for p in d.iterdir()] == [f.name] and not any((tmp_path / sh.TMP).iterdir())
    back = torch.load(f)
    assert back["Xnn"][0]["rgb_image"].dtype == torch.uint8 and sp.unpack_images(back["Xnn"]) == 4 and sh.same(good, back)
    assert sh.convert(str(f), str(tmp_path))["state"] == "already"
    assert r["fingerprint"] == sh.fingerprint(good) and sh.check(str(f), r["fingerprint"])["state"] == "identical"
    back["Ynn"][3]["command"][0, 2] += 1e-6
    assert sh.fingerprint(back) != r["fingerprint"]
    torch.save(back, tmp_path / "changed.pt")
    assert sh.check(str(tmp_path / "changed.pt"), r["fingerprint"])["state"] == "DIFFERENT"

    g = d / "observations002.pt"
    torch.save(data([im + 1e-5 for im in images(2)]), g)                 # not 8-bit pictures: nothing to pack
    before = g.read_bytes()
    assert sh.convert(str(g), str(tmp_path))["state"] == "kept" and g.read_bytes() == before
    h = d / "observations003.pt"
    torch.save(data(images(2)), h)
    before = h.read_bytes()
    real = sp.unpack_images
    monkeypatch.setattr(sp, "unpack_images", lambda s: (real(s), s[0]["rgb_image"].add_(1e-6))[0])   # a copy that differs
    assert sh.convert(str(h), str(tmp_path))["state"] == "kept" and h.read_bytes() == before
    assert not any((tmp_path / sh.TMP).iterdir())
