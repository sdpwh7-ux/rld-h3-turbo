import json
import zipfile
import numpy as np
import pytest
from rld_h3_turbo.clipbin import Timeline, unpack
from rld_h3_turbo.client import Comfy


@pytest.mark.parametrize("index", [-1, 3, True, 0.4])
def test_bad_position(index):
    t = Timeline(("a", "b", "c"), 720, 1, ("a.png",))
    with pytest.raises(IndexError):
        t.edit(index, "x")


@pytest.mark.parametrize("index,neighbors", [(0, (None, 1)), (1, (0, 2)), (2, (1, None))])
def test_cross_root_edit(tmp_path, monkeypatch, index, neighbors):
    calls = []
    monkeypatch.setattr("rld_h3_turbo.client.decode", lambda *a: np.zeros((175, 16, 16, 3), np.uint8))
    monkeypatch.setattr("rld_h3_turbo.client.stitch", lambda media, *args: [p.read_bytes() for p in media])

    class MockComfy(Comfy):
        def render(self, graph, **kw):
            calls.append(graph)
            root = self.outputs / "minimax_h3_bins" / graph["picker"]["inputs"]["project_name"]
            root.mkdir(parents=True, exist_ok=True)
            state = root / ".bin_index.json"
            clips = json.loads(state.read_text())["clips"] if state.exists() else []
            if len(calls) > 3:
                assert len(clips) == index
                assert len(graph["cond"]["inputs"]) == (9 if index < 2 else 8)
            key = str(len(calls))
            clips.insert(0, {"clip_id": key})
            state.write_text(json.dumps({"clips": clips}))
            (root / f"{key}.safetensors").write_bytes(b"latent")
            media = self.outputs / "test.mkv"
            media.write_bytes(key.encode())
            return media

    a, b = [MockComfy(tmp_path / k) for k in ("a", "b")]
    for c in (a, b):
        c.inputs.mkdir(parents=True)
    (a.inputs / "a.png").write_bytes(b"input")
    packed = tmp_path / "one.clipbin"
    before = a.stream(["a", "b", "c"], ["a.png"], tmp_path / "out.mp4", archive=packed)
    meta = unpack(packed, tmp_path / "loaded")
    assert meta.neighbors(index) == neighbors
    updated = tmp_path / "two.clipbin"
    after = b.reshoot(packed, index, "replacement", tmp_path / "edit.mp4", archive=updated)
    assert len(calls) == 4
    before[index] = b"4"
    assert before == after
    assert unpack(updated, tmp_path / "loaded2") == meta.edit(index, "replacement")


def test_traversal_blocked(tmp_path):
    archive = tmp_path / "unsafe.clipbin"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("manifest.json", json.dumps({"files": {"../x": ""}}))
        z.writestr("../x", "bad")
    with pytest.raises(ValueError):
        unpack(archive, tmp_path / "work")
    assert not (tmp_path / "x").exists()


def test_archive_corruption_is_detected(tmp_path):
    from rld_h3_turbo.clipbin import pack
    work = tmp_path / "data"
    for folder in ("bin", "refs", "media", "indices"):
        (work / folder).mkdir(parents=True)
    (work / "bin" / "clip.safetensors").write_bytes(b"a")
    (work / "refs" / "ref.png").write_bytes(b"b")
    for i in range(2):
        (work / "media" / f"{i}.mkv").write_bytes(b"c")
        (work / "indices" / f"{i}.json").write_text("{}")
    pack(work, Timeline(("a", "b"), 480, 1, ("ref.png",)), tmp_path / "ok.clipbin")
    bad = tmp_path / "bad.clipbin"
    with zipfile.ZipFile(tmp_path / "ok.clipbin") as original, zipfile.ZipFile(bad, "w") as invalid:
        for entry in original.namelist():
            invalid.writestr(entry, b"changed" if entry == "media/0.mkv" else original.read(entry))
    with pytest.raises(ValueError, match="Corrupt"):
        unpack(bad, tmp_path / "check")
