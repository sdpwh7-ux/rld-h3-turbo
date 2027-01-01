import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
import pytest

from benchmarks.run_rld_h3_bench16 import SCENES, draw_card, plan
from scripts.audit_sanitize import scan

ROOT = Path(__file__).resolve().parents[1]


def test_bench16(tmp_path):
    jobs = list(plan([480, 720, 1080], range(1, 17)))
    assert len(jobs) == 48
    assert len({j["scene"] for j in jobs}) == 16
    assert [j["frames"] for j in jobs[:16]] == [124]*14 + [481, 1399]
    for scene in SCENES:
        draw_card(scene, tmp_path / "card.png")
        with Image.open(tmp_path / "card.png") as im:
            assert im.size == (960, 1728)


def test_figures():
    pngs = sorted((ROOT / "assets" / "figures").glob("*.png"))
    assert len(pngs) == 5
    for png in pngs:
        with Image.open(png) as im:
            assert im.info["dpi"] == pytest.approx((300, 300), abs=.001)
            assert im.size == (3150, 1575)
        assert ET.parse(png.with_suffix(".svg")).getroot().tag.endswith("svg")


def test_bench16_measurements_and_demos():
    from benchmarks.run_rld_h3_bench16 import probe
    with (ROOT / "assets" / "measurements_bench16.csv").open() as f:
        brows = list(csv.DictReader(f))
    assert len(brows) == 48
    assert len({r["scene"] for r in brows}) == 16
    assert {int(r["route"]) for r in brows} == {480, 720, 1080}
    assert all(float(r["av_delta_ms"]) <= 50.0 and int(r["audio_sr"]) == 48000 for r in brows)
    demos = sorted((ROOT / "assets" / "demos").glob("*.mp4"))
    assert len(demos) == 6
    expected_dims = {"480": [480, 864], "720": [704, 1248], "1080": [1080, 1920]}
    for demo in demos:
        assert demo.stat().st_size < 2_000_000
        route = demo.stem.rsplit("-", 1)[-1]
        assert probe(demo) == [*expected_dims[route], 124, 48000, 2]


def test_measured_rows():
    with (ROOT / "assets" / "measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    windows = [r for r in rows if r["study"] == "window720"]
    assert len(windows) == 9
    assert max(float(r["peak_gib"]) for r in windows) == 42.605
    for row in (r for r in rows if r["study"] == "seams720"):
        ratios = [float(v) for k, v in row.items() if k.startswith("seam")]
        assert len(ratios) == 8
        assert max(ratios) == float(row["max_jump"])
        assert sum(ratios)/8 == pytest.approx(float(row["mean_jump"]), abs=.001)


def test_audit_detects_examples(tmp_path):
    (tmp_path / "test.md").write_text("vm" + "103 " + chr(0x1f600) + " game-" + "changer")
    (tmp_path / "huge.md").write_bytes(b"x"*1_000_000)
    assert {tag for tag, _ in scan(tmp_path)} == {"large", "forbidden", "emoji", "cliche"}


def test_exact_delivery_canvas_with_stub_refiner(tmp_path):
    import subprocess
    from benchmarks.run_rld_h3_bench16 import refine, probe
    from rld_h3_turbo.media import FF

    stage = tmp_path / "stage"
    stage.mkdir()
    source, out = tmp_path / "source.mp4", tmp_path / "out.mp4"
    subprocess.run(FF + ["-f", "lavfi", "-i", "color=s=64x96:r=24", "-f", "lavfi",
                         "-i", "anullsrc=r=48000:cl=stereo", "-t", str(131/24),
                         "-c:v", "libx264", "-c:a", "aac", str(source)], check=True)

    class Identity:
        def render(self, graph):
            part = tmp_path / graph["video"]["inputs"]["file"]
            assert probe(part)[2] == 124
            return part

    job = dict(prompts=["a"], frames=131, seed=42)
    refine(Identity(), source, "a.png", job, out, stage)
    assert probe(out) == [1080, 1920, 131, 48000, 2]
