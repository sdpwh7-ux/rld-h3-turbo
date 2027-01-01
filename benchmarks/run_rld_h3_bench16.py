#!/usr/bin/env python3
"""Print a 48-output plan offline. --execute runs the selected jobs on local ComfyUI."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw

from rld_h3_turbo import build_graph, refvsr_graph
from rld_h3_turbo.client import Comfy
from rld_h3_turbo.graphs import FIRST, OVERLAP
from rld_h3_turbo.media import FF, FPS


@dataclass(frozen=True)
class Scene:
    name: str
    action: str
    windows: int = 1

    @property
    def frames(self):
        return 124 if self.windows == 1 else FIRST + (self.windows-1)*(FIRST-OVERLAP)

    def prompts(self):
        start = ("Original paper cutout animation, vertical composition, natural room sound, "
                 "no music, no captions. Follow the palette and geometry of <Picture 1>. ")
        if self.windows == 1:
            return [start + self.action]
        beats = (
            "Introduce the two objects with open hands.", "Put down the disc and lift the cube.",
            "Show the upper edge of the cube.", "Rotate it slowly in place.",
            "Set it down on the same mark.", "Tap the edge of the disc.",
            "Lift the disc and tilt it gently.", "Return it to the table.",
            "Finish by waving once."
        )
        return [start + self.action + " " + beat + " Hold still at both ends."
                for beat in beats[:self.windows]]


SCENES = (
    Scene("portrait", 'Close-up of an adult presenter saying <d>[English]Watch the light change as I turn.</d>'),
    Scene("dialogue", 'Two seated adults. Left asks <d>[English]Ready?</d> Right replies <d>[English]Ready.</d>'),
    Scene("still-life", "Static tabletop with a red disc and a blue cube. Shadows move slightly."),
    Scene("daylight", "Outdoor sunlight breaks through the leaves of a tree."),
    Scene("kitchen", "Overhead kitchen view. Two hands roll a dough ball on a board."),
    Scene("street", "Side view of an adult walking slowly past plain street facades."),
    Scene("pour", "A thin stream of water pours into a clear glass."),
    Scene("wind", "A small triangular pennant flutters in a light breeze."),
    Scene("macro", "Macro focus shift from a coral button to a blue button."),
    Scene("reflection", "A circle of light reflects on rippling water at dusk."),
    Scene("pendulum", "A brass pendulum swings on a thin string, slowing gradually."),
    Scene("occlusion", "A blue block slides behind a red disc and emerges on the other side."),
    Scene("tracking", "The camera follows a red ball rolling along a smooth floor."),
    Scene("low-light", "A shaded lamp lights up in an otherwise dark room."),
    Scene("prop-swap", "Locked tripod, seated adult at a table with a disc and a cube.", 3),
    Scene("long-take", "Unbroken fixed shot of a seated adult teaching shapes at a table.", 9),
)


def draw_card(scene, path):
    """Original geometric reference cards. No fonts, photos or network assets."""
    night = scene.name in {"low-light", "reflection"}
    paper, ink, red, blue, gold = "#fae8c9", "#183053", "#e45543", "#35799a", "#f7ba4c"
    im = Image.new("RGB", (960, 1728), ink if night else paper)
    pen = ImageDraw.Draw(im)

    def disc(x, y, r, color):
        pen.ellipse((x-r, y-r, x+r, y+r), fill=color)

    def adult(x, y, s, color):
        pen.rounded_rectangle((x-1.4*s, y+s, x+1.4*s, y+4*s), radius=s, fill=color)
        disc(x, y, s, ink)
        disc(x, y+s*.23, s*.82, gold)
        for sign in (-1, 1):
            disc(x+sign*.33*s, y+.18*s, s*.065, ink)
        pen.arc((x-s*.3, y+s*.18, x+s*.3, y+s*.63), 0, 180, fill=ink, width=7)

    name = scene.name
    if name == "portrait":
        adult(480, 665, 354, blue)
    elif name == "dialogue":
        adult(236, 623, 151, red)
        adult(724, 623, 151, blue)
    elif name in {"daylight", "street"}:
        disc(740, 240, 112, gold)
        for x in range(0, 960, 240):
            pen.rectangle((x+99, 680, x+130, 1240), fill=ink)
            disc(x+114, 650, 170, "#549278")
        if name == "street":
            adult(360, 878, 74, red)
            for x in (302, 385):
                pen.rectangle((x, 1150, x+22, 1350), fill=ink)
    elif name == "wind":
        pen.rectangle((280, 409, 300, 1480), fill=ink)
        pen.polygon([(300, 420), (825, 562), (300, 761)], fill=red)
    elif name == "pour":
        pen.polygon([(330, 760), (625, 760), (594, 1170), (371, 1170)], fill=blue)
        pen.rectangle((456, 156, 480, 870), fill="#7ccae7")
    elif name == "pendulum":
        pen.line((480, 150, 230, 1010), fill=ink, width=10)
        disc(230, 1010, 127, gold)
    elif name == "reflection":
        disc(480, 660, 198, gold)
        for j in range(14):
            pen.line((247+j*11, 912+37*j, 713-j*11, 912+37*j), fill=blue, width=12)
    elif name == "low-light":
        pen.rectangle((465, 690, 495, 1280), fill=blue)
        pen.polygon([(338, 500), (622, 500), (770, 824), (190, 824)], fill=gold)
    elif name == "kitchen":
        pen.rounded_rectangle((100, 445, 860, 1210), radius=65, fill="#c58052")
        disc(480, 820, 198, paper)
        for x in (240, 720):
            pen.rounded_rectangle((x-81, 841, x+81, 1410), radius=81, fill=gold)
    else:
        if scene.windows > 1:
            adult(480, 542, 195, "#508673")
        pen.rectangle((0, 1092, 960, 1728), fill="#d6aa83")
        if name == "macro":
            disc(640, 788, 157, blue)
        elif name != "tracking":
            pen.rectangle((550, 771, 870, 1091), fill=blue)
        if name == "occlusion":
            disc(553, 919, 178, red)
        elif name == "long-take":
            disc(260, 928, 164, gold)
            disc(260, 928, 90, red)
        else:
            disc(260, 928, 164, red)
    im.save(path)


def contact_sheet(target):
    """Preview the original inputs without running any generation."""
    sheet = Image.new("RGB", (1536, 624), "white")
    with tempfile.TemporaryDirectory() as folder:
        card = Path(folder) / "card.png"
        for i, scene in enumerate(SCENES):
            draw_card(scene, card)
            with Image.open(card) as source:
                sheet.paste(source.resize((168, 302), Image.Resampling.LANCZOS),
                            (12 + i%8*192, 5 + i//8*312))
    sheet.save(target, dpi=(300, 300))


def plan(routes, numbers):
    for route in routes:
        for number in numbers:
            scene = SCENES[number-1]
            yield dict(route=route, scene=scene.name, number=number, seed=9000+number,
                       frames=scene.frames, prompts=scene.prompts(), input_route=480 if route == 1080 else None)


def probe(file):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
                                   "-show_streams", "-of", "json", str(file)])
    streams = json.loads(info)["streams"]
    v = next(x for x in streams if x["codec_type"] == "video")
    a = next(x for x in streams if x["codec_type"] == "audio")
    return [v["width"], v["height"], int(v["nb_read_frames"]), int(a["sample_rate"]), a["channels"]]


def refine(client, source, ref, job, destination, stage, schema=None):
    # Run full 124-frame batches. Repeat the last frame to fill a short final batch.
    # Keep the original audio clock when assembling the exact 1080 x 1920 canvas.
    listing = stage / "chunks.txt"
    chunks = []
    for start in range(0, job["frames"], 124):
        window = stage / f"input_{start}.mp4"
        subprocess.run(FF + ["-ss", str(start/FPS), "-i", str(source), "-vf",
                              "tpad=stop_mode=clone:stop_duration=6", "-af", "apad",
                              "-t", str(124/FPS), "-c:v", "libx264", "-crf", "10",
                              "-c:a", "aac", str(window)], check=True)
        video = f"{stage.name}/{window.name}"
        graph = refvsr_graph(video, ref, job["prompts"][0], job["seed"]+start,
                             prefix="vsr_" + stage.name, schema=schema)
        result = client.render(graph)
        chunk = stage / f"chunk_{start}.mp4"
        shutil.copyfile(result, chunk)
        chunks.append(f"file '{chunk.name}'")
    listing.write_text("\n".join(chunks) + "\n")
    subprocess.run(FF + ["-f", "concat", "-safe", "1", "-i", str(listing), "-i", str(source),
                         "-map", "0:v:0", "-map", "1:a:0", "-vf",
                         "setpts=N/(24*TB),scale=1080:1944,crop=1080:1920,setsar=1",
                         "-t", str(job["frames"]/FPS), "-r", "24", "-c:v", "libx264",
                         "-crf", "16", "-c:a", "copy", str(destination)], check=True)


def execute(client, jobs, out):
    from rld_h3_turbo.graphs import SIZES
    out.mkdir(parents=True, exist_ok=True)
    templates = [build_graph("test", ["x.png"], preset="prefixstream_t1p" if
                             len(job["prompts"]) > 1 else "turbo_3step", project="check")
                 if job["route"] != 1080 else refvsr_graph("x.mp4", "x.png", "test") for job in jobs]
    required = {v["class_type"] for g in templates for v in g.values()}
    schema = client.request("/object_info")
    missing = required - set(schema)
    if missing:
        raise RuntimeError(f"Missing nodes: {sorted(missing)}")
    for job in jobs:
        route, name = job["route"], job["scene"]
        target = out / f"{name}-{route}.mp4"
        spec = out / f"{name}-{route}.json"
        if target.exists() or spec.exists():
            raise FileExistsError(f"Use a fresh output folder for {name}-{route}")
        ref = f"rld_{name}_{job['seed']}.png"
        card = out / ref
        if not card.exists():
            draw_card(SCENES[job["number"]-1], card)
        with tempfile.TemporaryDirectory(dir=client.inputs) as folder:
            stage = Path(folder)
            shutil.copyfile(card, stage / ref)
            ref_in = f"{stage.name}/{ref}"
            start = time.monotonic()
            if route == 1080:
                refine(client, out / f"{name}-480.mp4", ref_in, job, target, stage, schema)
            elif len(job["prompts"]) == 1:
                shot = client.shot(job["prompts"][0], [ref_in], resolution=route, seed=job["seed"])
                shutil.copyfile(shot, target)
            else:
                client.stream(job["prompts"], [ref_in], target, resolution=route,
                              seed=job["seed"], archive=target.with_suffix(".clipbin"))
            elapsed = time.monotonic()-start
        observed = probe(target)
        expected = [*SIZES.get(route, (1080, 1920)), job["frames"], 48000, 2]
        if observed != expected:
            raise RuntimeError(f"{name}: observed {observed}, expected {expected}")
        with target.open("rb") as f:
            checksum = hashlib.sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                checksum.update(block)
        spec.write_text(json.dumps(dict(**job, seconds=elapsed, media=observed,
                                        sha256=checksum.hexdigest()), indent=2))
        print(target, f"{elapsed:.2f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--cards", type=Path, help="Write the reference sheet and exit")
    p.add_argument("--comfy-root", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--url", default="http://localhost:8188")
    p.add_argument("--scene", type=int, nargs="+", choices=range(1, 17), default=range(1, 17))
    p.add_argument("--routes", nargs="+", type=int, choices=(480, 720, 1080), default=[480, 720, 1080])
    args = p.parse_args()
    jobs = list(plan(sorted(set(args.routes)), sorted(set(args.scene))))
    if args.cards:
        contact_sheet(args.cards)
    elif not args.execute:
        print(json.dumps(jobs, indent=2))
    elif args.comfy_root:
        execute(Comfy(args.comfy_root, args.url), jobs, args.out)
    else:
        p.error("--execute requires --comfy-root")


if __name__ == "__main__":
    main()
