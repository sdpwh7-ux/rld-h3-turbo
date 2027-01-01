import json
import subprocess
import numpy as np
import pytest

from rld_h3_turbo.media import TICK, encode, morph, stitch, decode
from comfyui_nodes import H3FastSaveVideo


def test_flow_gate_and_locality():
    a = np.zeros((12, 64, 64, 3), np.uint8)
    b = a.copy()
    assert not morph(a, b)
    b[:] = 180
    assert not morph(a, b, n=0)
    assert morph(a, b, n=3)
    assert np.all(a[:-3] == 0) and np.all(b[3:] == 180)
    assert np.all((a[-1] > 0) & (a[-1] < b[0]) & (b[0] < 180))


@pytest.mark.parametrize("n", [-1, 9, 0.5, True])
def test_bad_span(n):
    with pytest.raises(ValueError):
        morph([], [], n)


def test_cpu_fallback_and_real_stitch(tmp_path, monkeypatch):
    # Emulate an unavailable hardware encoder while running the software codec for real.
    original = subprocess.Popen
    attempts = []

    def run(cmd, *args, **kw):
        if "-c:v" in cmd:
            pos = cmd.index("-c:v")+1
            attempts.append(cmd[pos])
            if cmd[pos] == "h264_nvenc":
                cmd[pos] = "unavailable_encoder"
        return original(cmd, *args, **kw)

    monkeypatch.setattr(subprocess, "Popen", run)
    frame = np.full((64, 64, 3), [52, 140, 212], dtype="uint8")
    clip = tmp_path / "part.mkv"
    assert encode(clip, lambda: iter([frame]*175), (175, *frame.shape),
                  np.zeros((175*TICK, 1)), cache=True) == "libx264"
    assert attempts == ["h264_nvenc", "libx264"]
    assert abs(decode(clip, 64, 64).astype(float)-frame).mean() < 4
    out = tmp_path / "join.mp4"
    stitch([clip]*3, out, (64, 64), encoder="libx264")
    streams = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)]))["streams"]
    video, audio = streams
    assert int(video["nb_frames"]) == 481
    assert video["color_space"] == "bt709"
    assert audio["sample_rate"] == "48000" and audio["channels"] == 2
    assert abs(float(video["duration"])-float(audio["duration"])) < .001


def test_node_filename(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "folder_paths", object())
    with pytest.raises(ValueError):
        H3FastSaveVideo().save(None, None, "../out")


def test_save_node_real_audio_resampling(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_output_directory=lambda: tmp_path))

    class Tensor:
        def __init__(self, data):
            self.data = data

        def detach(self):
            return self

        float = cpu = detach

        def numpy(self):
            return self.data

    class Images:
        shape = (24, 64, 64, 3)

        def __iter__(self):
            return iter([Tensor(np.full(self.shape[1:], 0.5))]*24)

    wave = {"waveform": [Tensor(np.zeros((1, 44100)))], "sample_rate": 44100}
    saved = H3FastSaveVideo().save(Images(), wave, encoder="libx264")["ui"]
    file = tmp_path / saved["videos"][0]["filename"]
    assert saved["encoder"] == ["libx264"]
    sound = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_streams", "-of", "json", str(file)]))
    assert sound["streams"][0]["sample_rate"] == "48000"
    assert sound["streams"][0]["channels"] == 2
