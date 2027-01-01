"""Portable timelines. Only immutable data files cross machines."""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile, ZIP_STORED

from .graphs import SIZES


@dataclass(frozen=True)
class Timeline:
    prompts: tuple[str, ...]
    resolution: int
    seed: int
    refs: tuple[str, ...]
    version: int = 1

    def __post_init__(self):
        if self.version != 1 or self.resolution not in SIZES:
            raise ValueError("Unsupported format or size")
        if not 2 <= len(self.prompts) <= 10 or not all(p.strip() for p in self.prompts):
            raise ValueError("Expected 2..10 nonempty windows")
        if len(set(self.refs)) != len(self.refs) or not 1 <= len(self.refs) <= 9 or any(
            Path(name).name != name or Path(name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp")
            for name in self.refs
        ):
            raise ValueError("Expected simple reference filenames")

    def neighbors(self, index):
        if type(index) is not int or not 0 <= index < len(self.prompts):
            raise IndexError("Reshoot outside timeline")
        return index-1 if index else None, index+1 if index+1 < len(self.prompts) else None

    def edit(self, index, prompt):
        self.neighbors(index)
        parts = list(self.prompts)
        parts[index] = prompt
        return Timeline(tuple(parts), self.resolution, self.seed, self.refs)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def allowed(name):
    path = PurePosixPath(name)
    return (not path.is_absolute() and ".." not in path.parts and "\\" not in name
            and ":" not in name and str(path) == name and len(path.parts) >= 2
            and path.parts[0] in {"refs", "bin", "media", "indices"}
            and path.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg", ".mkv",
                                        ".safetensors", ".json"})


def validate_files(timeline, names):
    required = {f"refs/{name}" for name in timeline.refs}
    for i in range(len(timeline.prompts)):
        required.update((f"media/{i}.mkv", f"indices/{i}.json"))
    if not required <= set(names) or not any(x.endswith(".safetensors") for x in names):
        raise ValueError("Missing media, latent, index or reference")


def pack(work, timeline, target):
    files = {}
    for file in sorted(work.rglob("*")):
        if file.is_symlink():
            raise ValueError("No symlinks in a ClipBin")
        name = file.relative_to(work).as_posix()
        if file.is_file() and allowed(name) and name != "bin/.bin_index.json":
            files[name] = digest(file)
    validate_files(timeline, files)
    with ZipFile(target, "x", compression=ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps(dict(timeline=asdict(timeline), files=files)))
        for name in files:
            z.write(work / name, name)


def unpack(source, work, limit=2**30):
    """Extract into a new directory. Use only archives from trusted collaborators."""
    work.mkdir(parents=True, exist_ok=False)
    with ZipFile(source) as z:
        entries = z.infolist()
        names = set(z.namelist())
        if (len(names) != len(entries) or len(names) > 4096
                or sum(i.file_size for i in entries) > limit
                or any(i.compress_type != ZIP_STORED for i in entries)
                or "manifest.json" not in names or z.getinfo("manifest.json").file_size > 2**20):
            raise ValueError("Unexpected archive layout")
        meta = json.loads(z.read("manifest.json"))
        hashes = meta["files"]
        if names != set(hashes) | {"manifest.json"} or not all(map(allowed, hashes)):
            raise ValueError("Unexpected archive entry")
        spec = meta["timeline"]
        timeline = Timeline(**{**spec, "prompts": tuple(spec["prompts"]), "refs": tuple(spec["refs"])})
        validate_files(timeline, hashes)
        for name, expected in hashes.items():
            dest = work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(dest) != expected:
                raise ValueError("Corrupt ClipBin member")
        return timeline
