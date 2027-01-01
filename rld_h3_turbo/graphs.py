"""API-format ComfyUI graphs for pi-H3 and optional TaoMate refinement."""
from dataclasses import dataclass
import json
import re

BASE = "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors"
OFFICIAL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
ADAPTER = "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"
VIDEO = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO = "minimax_h3_audio_vae_fp32.safetensors"
TEXT = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
SIZES = {480: (480, 864), 720: (704, 1248)}
FPS, FIRST, OVERLAP = 24, 175, 22


@dataclass(frozen=True)
class Preset:
    steps: int
    stream: bool = False
    reshoot: bool = False
    keep_hot: bool = True
    seam_morph: int = 0

    @property
    def final_step_size_scale(self):
        return {3: 1 / 3, 4: 0.5}[self.steps]


PRESETS = {
    "turbo_3step": Preset(3),
    "hq_4step": Preset(4),
    "prefixstream_t1p": Preset(3, stream=True, seam_morph=3),
    "prefixstream_reshoot": Preset(3, stream=True, reshoot=True, seam_morph=3),
}


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def spark(source, extra=0):
    return node("BlockSparseAttention", model=[source, 0], selection="spark-attn",
                start_percent=0.0, end_percent=1.0, dense_blocks="", min_tokens=12288,
                extra_tokens=extra, sink_conditioning="exact_kv_and_rows",
                verbose=False, **{"selection.keep_percent": 20.0})


def loaders(model):
    return {
        "base": node("UNETLoader", unet_name=model, weight_dtype="default"),
        "text": node("CLIPLoader", clip_name=TEXT, type="minimax", device="default"),
        "vae": node("VAELoader", vae_name=VIDEO),
        "audio_vae": node("VAELoader", vae_name=AUDIO),
        "euler": node("KSamplerSelect", sampler_name="euler"),
    }


def build_graph(prompt, refs, *, preset="turbo_3step", resolution=720, seed=42,
                prefix="take", project=None, landscape=False, base=BASE,
                bridge=None, selection="latest"):
    """Build a single independent shot or one window of a PrefixStream project."""
    p = PRESETS[preset]
    if isinstance(refs, str) or not 1 <= len(refs) <= 9 or not prompt.strip():
        raise ValueError("Provide a prompt and 1 to 9 ComfyUI input filenames")
    if p.stream and not re.fullmatch(r"[A-Za-z0-9_-]+", project or ""):
        raise ValueError("A simple, unique project name is required")
    width, height = SIZES[resolution]
    g = loaders(base)
    refs_in = {}
    for i, image in enumerate(refs):
        g[f"ref{i}"] = node("LoadImage", image=image)
        refs_in[f"ref_images.ref_image_{i}"] = [f"ref{i}", 0]
    g.update(
        cond=node("MiniMaxH3ReferenceToVideo", clip=["text", 0], vae=["vae", 0],
                  prompt=prompt, width=height if landscape else width,
                  height=width if landscape else height, ref_image_size="match",
                  length=FIRST if p.stream else 124, **refs_in),
        adapter=node("Load LakonLab Adapter", model=["base", 0],
                     adapter_name=ADAPTER, adapter_strength=1.0),
        shift=node("MiniMaxH3SigmaShift", model=["adapter", 0],
                   shift_video=12.0, shift_audio=3.0),
        spark=spark("shift"),
        noise=node("RandomNoise", noise_seed=seed),
    )
    model, cond, latent = ["spark", 0], ["cond", 0], ["cond", 1]
    if p.stream:
        g.update(
            config=node("MiniMaxPrefixCacheConfig", cache_mode="Native Masked AV (Recommended)",
                        continuation_frames=str(OVERLAP), audio_tail_carryover="Match Video Handover",
                        audio_feather_ticks=0, video_context_denoise=0.0,
                        audio_continuation_mode="Auto (Recommended)",
                        anchor_sink_mode="Talking Head (口播模式)", tail_noise_aug=0.0,
                        spectral_clamp_strength=0.0, dit_feature_guard=0.55, ref_lighting_balance=1.0),
            picker=node("MiniMaxClipBinTreePicker", project_name=project,
                        mode="Auto (首段全新 / 后续自动接力)", filter_rating="All (1-5 \u2b50)",
                        clip_selection=selection, custom_clip_path="", export_start_clip_id="",
                        branch_cut_frames=0, scene_cut_after_id="", view_mode="Tree (关系树)",
                        export_replacement="", bridge_selection=json.dumps(bridge) if bridge else "",
                        mask_locks="", sampling_stage="two_pass"),
            context=node("MiniMaxPrefixCacheApplier", model=model, conditioning=cond,
                         cache_config=["config", 0], context_latent=["picker", 0], target_latent=latent),
            keys=node("RLDH3Keys", conditioning=["context", 1]),
            store=node("PrefixStreamClipBinSaver", latent=["sample", 0],
                       project_name=project, clip_context=["picker", 6], prompt=prompt),
        )
        model, cond, latent = ["context", 0], ["keys", 0], ["context", 3]
    g.update(
        schedule=node("pi-Flow Scheduler", model=model, steps=p.steps,
                      min_raw_t=0.0, max_raw_t=1.0,
                      final_step_size_scale=p.final_step_size_scale),
        guider=node("BasicGuider", model=model, conditioning=cond),
        sample=node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0],
                    sampler=["euler", 0], sigmas=["schedule", 0], latent_image=latent),
        pixels=node("DWD Decode", samples=["sample", 0]),
        audio=node("VAEDecodeAudio", samples=["sample", 0], vae=["audio_vae", 0]),
        save=node("H3FastSaveVideo", images=["pixels", 0], audio=["audio", 0],
                  filename_prefix=prefix, cache=p.stream, encoder="auto"),
    )
    return g


def refvsr_graph(video, reference, prompt, seed=42, prefix="refined", schema=None):
    """Refine a 480 x 864 ComfyUI input video at 2x with a reference image."""
    g = loaders(OFFICIAL)
    g.update(
        video=node("LoadVideo", file=video),
        ref=node("LoadImage", image=reference),
        up=node("TaoMateUpsamplerLoader", model_name="TaoMate-RefVSR-upsampler.safetensors"),
        lora=node("LoraLoaderModelOnly", model=["base", 0],
                  lora_name="TaoMate-RefVSR-1550-raw-PCA-r16.safetensors", strength_model=1.0),
        spark=spark("lora", 256),
        prep=node("TaoMateVSRPrepare", video=["video", 0], vae=["vae", 0],
                  audio_vae=["audio_vae", 0], scale=2, output_width=0, output_height=0),
        upsample=node("MiniMaxH3LatentUpscaleWithModel", model=["up", 0],
                      samples=["prep", 0], width=["prep", 1], height=["prep", 2]),
        cond=node("TaoMateVSRConditioning", clip=["text", 0], vae=["vae", 0],
                  prompt=prompt, short_edge=768, reference_1=["ref", 0]),
        vsr=node("TaoMateVSRSampling", model=["spark", 0], samples=["upsample", 0],
                 steps=2, sigma=0.5, seed=seed),
        guider=node("BasicGuider", model=["vsr", 0], conditioning=["cond", 0]),
        sample=node("SamplerCustomAdvanced", noise=["vsr", 2], guider=["guider", 0],
                    sampler=["euler", 0], sigmas=["vsr", 3], latent_image=["vsr", 1]),
        decode=node("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        finish=node("TaoMateVSRFinish", images=["decode", 0], info=["prep", 3]),
        save=node("SaveVideo", video=["finish", 0], filename_prefix=prefix,
                  format="auto", **{"format.codec": "auto"}),
    )
    if schema:
        # The backend input name and SaveVideo codec fields vary by ComfyUI version.
        required = schema.get("ModelAttentionBackend", {}).get("input", {}).get("required", {})
        for key, spec in required.items():
            if key != "model" and isinstance(spec[0], list) and "comfy kitchen attention" in spec[0]:
                g["backend"] = node("ModelAttentionBackend", model=["lora", 0],
                                    **{key: "comfy kitchen attention"})
                g["spark"]["inputs"]["model"] = ["backend", 0]
                break
        save = g["save"]["inputs"]
        fields = schema["SaveVideo"]["input"]["required"]
        if "codec" in fields:
            save.pop("format.codec")
            save["codec"] = "h264" if "h264" in fields["codec"][0] else "auto"
        if "mp4" in fields.get("format", [[]])[0]:
            save["format"] = "mp4"
    return g
