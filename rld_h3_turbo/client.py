"""Local ComfyUI client. The process shares ComfyUI input and output directories."""
from pathlib import Path
import json
import shutil
import tempfile
import time
import uuid
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from .clipbin import Timeline, pack, unpack
from .graphs import PRESETS, SIZES, OVERLAP, build_graph
from .media import decode, stitch


class Comfy:
    def __init__(self, root, url="http://localhost:8188", timeout=1200):
        self.root = Path(root).resolve()
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.inputs = self.root / "input"
        self.outputs = self.root / "output"

    def request(self, route, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = Request(self.url + route, body, {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=60) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode(errors="replace")) from exc

    def render(self, graph, *, keep_hot=True):
        # Stable loader inputs allow ComfyUI to reuse cached weights across prompts.
        if not keep_hot:
            self.request("/free", {"unload_models": True, "free_memory": True})
        job = self.request("/prompt", {"prompt": graph})["prompt_id"]
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            record = self.request("/history/" + job).get(job)
            if not record:
                time.sleep(0.1)
                continue
            if record.get("status", {}).get("status_str") == "error":
                raise RuntimeError(record["status"])
            saved = record["outputs"]["save"]
            for values in saved.values():
                for item in values if isinstance(values, list) else []:
                    if isinstance(item, dict) and "filename" in item:
                        path = (self.outputs / item.get("subfolder", "") / item["filename"]).resolve()
                        if path.is_relative_to(self.outputs) and path.is_file():
                            return path
            raise RuntimeError("Missing local output. Check the shared ComfyUI root.")
        raise TimeoutError(job)

    def shot(self, prompt, refs, **options):
        preset = PRESETS[options.get("preset", "turbo_3step")]
        if preset.stream:
            raise ValueError("Use stream() for a timeline")
        return self.render(build_graph(prompt, refs, **options), keep_hot=preset.keep_hot)

    def stream(self, prompts, refs, destination, *, resolution=720, seed=42,
               archive=None, seam_morph=3):
        """refs are filenames already present in the input directory."""
        timeline = Timeline(tuple(prompts), resolution, seed, tuple(Path(r).name for r in refs))
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            for name in ("refs", "media", "indices"):
                (work / name).mkdir()
            for ref in refs:
                if not (self.inputs / ref).resolve().is_relative_to(self.inputs):
                    raise ValueError("Reference must be a ComfyUI input")
                shutil.copyfile(self.inputs / ref, work / "refs" / Path(ref).name)
            return self._run(work, timeline, destination, archive, seam_morph)

    def reshoot(self, source, index, prompt, destination, *, archive=None,
                seed=101, seam_morph=3, bridge=None):
        """Replay one window. Use a new archive name for non-destructive edits."""
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "take"
            timeline = unpack(source, work).edit(index, prompt)
            return self._run(work, timeline, destination, archive, seam_morph, index, seed, bridge)

    def _run(self, work, timeline, destination, archive, seam_morph,
             index=None, seed=None, bridge=None):
        from PIL import Image
        if type(seam_morph) is not int or not 0 <= seam_morph <= 8:
            raise ValueError("seam_morph must be an integer from 0 to 8")
        if archive and Path(archive).exists():
            raise FileExistsError(archive)
        size = SIZES[timeline.resolution]
        project = "rld_" + uuid.uuid4().hex
        root = self.outputs / "minimax_h3_bins" / project
        media = [work / "media" / f"{i}.mkv" for i in range(len(timeline.prompts))]
        preset = "prefixstream_t1p" if index is None else "prefixstream_reshoot"
        indices = range(len(media)) if index is None else [index]
        with tempfile.TemporaryDirectory(dir=self.inputs) as stage:
            stage = Path(stage)
            refs = []
            for name in timeline.refs:
                shutil.copyfile(work / "refs" / name, stage / name)
                refs.append(f"{stage.name}/{name}")
            selection, right = "latest", None
            if index is not None:
                left, right = timeline.neighbors(index)
                if left is not None or bridge:
                    shutil.copytree(work / "bin", root)
                    snapshot = left if left is not None else len(media)-1
                    shutil.copyfile(work / "indices" / f"{snapshot}.json", root / ".bin_index.json")
                    if left is not None:
                        selection = json.loads((root / ".bin_index.json").read_text())["clips"][0]["clip_id"]
                if right is not None and not bridge:
                    if len(refs) >= 9:
                        raise ValueError("Reserve one reference slot for the right neighbor")
                    guide = decode(media[right], *size)[OVERLAP].copy()
                    Image.fromarray(guide).save(stage / f"{project}.png")
                    refs.append(f"{stage.name}/{project}.png")
            for i in indices:
                prompt = timeline.prompts[i]
                if index is not None and not bridge and right is not None:
                    prompt += f" End with the pose and framing in <Picture {len(refs)}>."
                graph = build_graph(prompt, refs, preset=preset, resolution=timeline.resolution,
                                    seed=timeline.seed+i if index is None else seed,
                                    prefix=f"{project}_{i}", project=project, bridge=bridge,
                                    selection=selection)
                cache = self.render(graph, keep_hot=PRESETS[preset].keep_hot)
                shutil.move(cache, media[i])
                selection = json.loads((root / ".bin_index.json").read_text())["clips"][0]["clip_id"]
                shutil.copyfile(root / ".bin_index.json", work / "indices" / f"{i}.json")
            if archive:
                shutil.copytree(root, work / "bin", dirs_exist_ok=True)
                pack(work, timeline, archive)
            # Only remove outputs in the uniquely named project after successful capture.
            shutil.rmtree(root)
        return stitch(media, destination, size, seam_morph)
