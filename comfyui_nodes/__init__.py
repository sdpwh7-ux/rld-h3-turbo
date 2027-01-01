"""ComfyUI custom nodes. The loader supplies folder_paths and torch."""
import uuid
from pathlib import Path
import re

import numpy as np
from rld_h3_turbo.media import encode


class RLDH3Keys:
    CATEGORY = "RLD/H3"
    FUNCTION = "select"
    RETURN_TYPES = ("CONDITIONING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",)}}

    def select(self, conditioning):
        output = []
        for embedding, meta in conditioning:
            updated = meta.copy()
            if meta.get("minimax_refs"):
                updated["minimax_refs"] = [
                    ref for ref in meta["minimax_refs"]
                    if not ref.get("_minimax_root_ref2v") or ref.get("kind") == "image"
                ]
            output.append([embedding, updated])
        return (output,)


class H3FastSaveVideo:
    CATEGORY = "RLD/H3"
    FUNCTION = "save"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "audio": ("AUDIO",),
            "filename_prefix": ("STRING", {"default": "take"}),
            "encoder": (["auto", "libx264", "h264_nvenc"],),
            "cache": ("BOOLEAN", {"default": False}),
        }}

    def save(self, images, audio, filename_prefix="take", encoder="auto", cache=False):
        import folder_paths
        if not re.fullmatch(r"[A-Za-z0-9_-]+", filename_prefix):
            raise ValueError("Use a simple filename prefix")
        name = filename_prefix + "_" + uuid.uuid4().hex + (".mkv" if cache else ".mp4")
        path = Path(folder_paths.get_output_directory()) / name

        def rgb():
            for image in images:
                yield np.rint(image.detach().float().cpu().numpy().clip(0, 1)*255).astype("uint8")

        pcm = audio["waveform"][0].detach().float().cpu().numpy().T
        codec = encode(path, rgb, tuple(images.shape), pcm, audio["sample_rate"],
                       encoder=encoder, cache=cache)
        return {"ui": {"videos": [{"filename": name, "subfolder": "", "type": "output"}],
                       "encoder": [codec]}}


NODE_CLASS_MAPPINGS = {"H3FastSaveVideo": H3FastSaveVideo, "RLDH3Keys": RLDH3Keys}
NODE_DISPLAY_NAME_MAPPINGS = {"H3FastSaveVideo": "RLD H3 • Save with audio",
                               "RLDH3Keys": "RLD H3 • Keep image anchors"}
