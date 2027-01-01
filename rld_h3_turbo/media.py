"""Bounded-memory RGB output, native audio and optical flow at window edges."""
from pathlib import Path
from contextlib import suppress
import subprocess
import tempfile

import numpy as np

from .graphs import FPS, FIRST, OVERLAP

RATE = 48000
TICK = RATE // FPS
FF = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]


def encode(path, frames, shape, pcm, rate=RATE, *, encoder="auto", cache=False):
    """frames() must return a fresh RGB8 iterator for each codec attempt."""
    path = Path(path)
    count, height, width, channels = shape
    if count < 1 or channels != 3 or height % 2 or width % 2:
        raise ValueError("Need even-sized RGB frames")
    if pcm.ndim != 2 or pcm.shape[1] not in (1, 2) or not pcm.size or rate <= 0:
        raise ValueError("Expected time-major mono or stereo audio")
    if encoder not in ("auto", "libx264", "h264_nvenc"):
        raise ValueError(encoder)
    codecs = ("h264_nvenc", "libx264") if encoder == "auto" else (encoder,)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        audio = Path(folder) / "audio.f32"
        np.asarray(pcm, dtype="<f4").tofile(audio)
        dest = Path(folder) / ("clip.mkv" if cache else "clip.mp4")
        for codec in codecs:
            quality = "10" if cache else "17"
            opts = (["-preset", "p4", "-rc", "vbr", "-cq", quality, "-b:v", "0"]
                    if codec == "h264_nvenc" else ["-preset", "veryfast", "-crf", quality])
            cmd = FF + [
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-r", str(FPS), "-i", "pipe:0", "-f", "f32le", "-ar", str(rate),
                "-ac", str(pcm.shape[1]), "-i", str(audio), "-c:v", codec, *opts,
                "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-af", f"aresample={RATE},apad,atrim=end_sample={count*TICK}",
                "-ac", "2", "-ar", str(RATE),
                *(["-c:a", "pcm_s16le"] if cache else
                  ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]), str(dest)]
            with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log) as proc:
                written = 0
                try:
                    for frame in frames():
                        if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                            raise ValueError("Invalid RGB8 frame")
                        proc.stdin.write(frame.tobytes())
                        written += 1

                except BrokenPipeError:
                    pass
                finally:
                    with suppress(BrokenPipeError):
                        proc.stdin.close()
                if proc.wait() == 0:
                    if written != count:
                        raise ValueError(f"Expected {count} frames, got {written}")
                    dest.replace(path)
                    return codec
                log.seek(0)
                error = log.read().decode(errors="replace")
    raise RuntimeError(error)


def morph(left, right, n=3, threshold=2.0):
    """In-place correction on uint8 RGB window tails, with a local motion gate."""
    if type(n) is not int or not 0 <= n <= 8 or min(len(left), len(right)) < n:
        raise ValueError("Use 0..8 frames on each side of the cut")
    if not n:
        return False
    near = np.concatenate((left[-8:, ::4, ::4], right[:8, ::4, ::4])).astype("f")
    changes = np.abs(np.diff(near, axis=0)).mean(axis=(1, 2, 3))
    cut = min(8, len(left)) - 1
    local = np.delete(changes, cut)
    if changes[cut] < threshold * max(float(np.median(local)) if local.size else 0, 0.0255):
        return False
    import cv2
    a, b = left[-1].copy(), right[0].copy()
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b)]
    y, x = np.indices(a.shape[:2], dtype="f")
    grid = np.stack((x, y), axis=-1)

    def field(i):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return cv2.GaussianBlur(dis.calc(gray[i], gray[1-i], None), (0, 0), 3)

    def move(img, offsets, fraction):
        return cv2.remap(img, grid + offsets * fraction, None, cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)

    forward, backward = field(0), field(1)
    for j in range(-n, n):
        u = (j + n + 1) / (2*n + 1)
        t = u**2 * (3 - 2*u)
        src = left[j] if j < 0 else a
        dst = b if j < 0 else right[j]
        mix = cv2.addWeighted(move(src, backward, t), 1-t, move(dst, forward, 1-t), t, 0)
        (left if j < 0 else right)[j] = mix
    return True


def decode(path, width, height):
    """Read one window only, preserving BT.709 coefficients."""
    cmd = FF + ["-i", str(path), "-vf", "scale=in_color_matrix=bt709",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.uint8).reshape(FIRST, height, width, 3).copy()


def stitch(parts, path, size, seam_morph=3, encoder="auto"):
    """Join 175-frame caches. Overlap is consumed once in both time bases."""
    width, height = size
    if not parts:
        raise ValueError("Empty timeline")
    audio = []
    for i, part in enumerate(parts):
        raw = subprocess.check_output(FF + ["-i", str(part), "-vn", "-f", "f32le",
                                             "-ac", "2", "-ar", str(RATE), "pipe:1"])
        track = np.frombuffer(raw, dtype="<f4").reshape(FIRST*TICK, 2)
        if i:
            cut = OVERLAP*TICK
            # Blend corresponding samples before the cut without changing length.
            span = RATE // 100
            t = np.linspace(0, 1, span, dtype="f")[:, None]
            audio[-1][-span:] = (1-t)*audio[-1][-span:] + t*track[cut-span:cut]
            track = track[cut:]
        audio.append(track.copy())

    def frames():
        last = decode(parts[0], width, height)
        for part in parts[1:]:
            current = decode(part, width, height)[OVERLAP:]
            morph(last, current, seam_morph)
            yield from last
            last = current
        yield from last

    length = FIRST + (len(parts)-1)*(FIRST-OVERLAP)
    return encode(path, frames, (length, height, width, 3), np.concatenate(audio), encoder=encoder)
