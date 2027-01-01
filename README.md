# RLD H3 Turbo

**RLD Research** (RLD TECHNOLOGIES LLC) · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

**Three sampling steps for pi-H3 1.5. One editable timeline for a fixed camera.** Generate a short audiovisual shot with MiniMax-H3 in ComfyUI, extend it with PrefixStream, or replace a single window on a different machine.

[Research note](docs/hf_blog_en.md) · [中文技术报告](docs/hf_blog_zh.md) · [Measurements](assets/measurements.csv) · [16-scene protocol](benchmarks/run_rld_h3_bench16.py) · [Offline checks](docs/offline_checks.md) · [MIT](LICENSE)

A 124-frame shot at 704 × 1248 took **15.80 s** with a warm three-step sampler on a 96 GB RTX PRO 6000 Blackwell Server Edition. The four-step PI-4 reference took **27.82 s** with a reload and **24.72 s** warm. That gives **1.76×** and **1.56×** respectively. Neither comparison establishes a general 2× speedup.

These are historical research runs, including separate trials for long takes and refinement. The independent package and public 16-scene suite await GPU replication. We include the aggregate data and original generated reference cards as code. No weights, recorded voices or training media are bundled.

![Wall-time waterfall from PI-4 to three-step H3](assets/figures/fig1_waterfall.png)

## Choose a path

| Python preset | Use | Parameters |
|---|---|---|
| `turbo_3step` | Short shot, 124 frames at 24 fps | Native Spark-Attn, PI-4 adapter, final scale 1/3 |
| `hq_4step` | Four-step comparison or closer inspection | Same native attention, final scale 1/2 |
| `prefixstream_t1p` | Fixed-camera speech and small tabletop movements | 175 frames per window, 22 carried forward, 3-step sampling, flow radius 3 |
| `prefixstream_reshoot` | Edit one first, middle or last window | Restore a portable ClipBin, regenerate once, reuse all other caches |

The two short presets use DWD for video and the H3 audio VAE. `H3FastSaveVideo` streams RGB and audio to one FFmpeg process for 48 kHz stereo AAC and BT.709 H.264. Auto mode retries with libx264 if NVENC fails. This CPU fallback covers encoding only. `keep_hot=True` skips explicit model eviction between submissions. ComfyUI can still evict weights under memory pressure.

## Install

Use Python 3.10 or later in the ComfyUI environment. Install this checkout as `custom_nodes/rld-h3-turbo`, run the following from its root, and restart ComfyUI.

```sh
python -m pip install -e .
ffmpeg -version
ffprobe -version
```

The historical stack used [ComfyUI v0.50.0](https://github.com/Comfy-Org/ComfyUI), comfy-kitchen 0.2.45, [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) and [PrefixStream v2.10.0](https://github.com/knoic/ComfyUI-MiniMaxH3-PrefixStream). Install the latter for long takes. Add [ComfyUI-TaoMate-RefVSR](https://github.com/1Kynx/ComfyUI-TaoMate-RefVSR) for refinement. The node menu adds **RLD/H3**. The Python client runs alongside the server and shares its default input and output directories.

| ComfyUI model folder | Expected local files |
|---|---|
| `diffusion_models` | `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` |
| `text_encoders` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` and `minimax_h3_audio_vae_fp32.safetensors` |
| `loras` | `pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` |
| RefVSR option | Official Ref2VA UNet, PCA r16 LoRA and upsampler per the extension instructions. See [exact names](rld_h3_turbo/graphs.py). |

Obtain model files under their respective licenses. See [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) and [TaoMate-RefVSR](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR). The MIT grant covers the code here. The H3 and RefVSR research terms restrict use, including commercial use. Obtain appropriate permission before commercial deployment.

## Run a shot, then edit a take

Place an image you can use in ComfyUI's input directory as `desk.png`. Run the following from the ComfyUI root after installing the package. The default server address is `http://localhost:8188`.

```python
from rld_h3_turbo.client import Comfy

client = Comfy(".")
refs = ["desk.png"]
scene = "Fixed camera facing the seated presenter and two shapes in <Picture 1>. "
print(client.shot(scene + "She waves.", refs, preset="turbo_3step"))
prompts = [scene + action for action in (
    "She points at the circle.",
    "She sets down the circle and lifts the cube.",
    "She holds the cube steady and smiles.",
)]
client.stream(prompts, refs, "take.mp4", archive="take.clipbin")
client.reshoot("take.clipbin", 1, scene + "She turns the cube slowly.",
               "edited.mp4", archive="edited.clipbin")
```

To move to another GPU, transfer only the trusted `.clipbin` and use an equivalent installed stack. It contains prompts, reference images, indices, latent files, and compressed windows with PCM audio. Check the contents before sharing. The format uses SHA-256 checksums for corruption detection and does not authenticate the sender. Use a fresh archive filename for each revision. Indices start at zero.

The public editor uses left context when available and an extra right-hand image reference for first or middle edits. Leave one of nine image slots free. It also accepts an upstream picker payload via `bridge=`. The historical middle edits used dual latent constraints. Their **37.54–38.39 dB** decoded PSNR is a reference result, not a guarantee for the image-guided path. Unchanged cache files are reused byte for byte. Output pixels can change near joins and during encoding.

![Window timing and memory](assets/figures/fig2_windows.png)

## When to cut

- **Pass** — A stationary camera with both props visible. Finish each exchange within a window.
- **Conditional** — Two seated speakers can alternate. Keep the native track and avoid single-speaker voice conversion. Keep props close to their original positions.
- **Split the shot** — Walking toward the camera, zooms and large framing changes conflict with the first-frame Anchor Sink. Film independent shots. Optical flow cannot reconstruct missing geometry.

The nominal 20 s and 60 s configurations produce **481 frames (20.04 s)** and **1,399 frames (58.29 s)**. The nine-window run took 243.70 s. GPU peaks ranged from 42.50 to 42.61 GiB with no upward trend. Host memory reached 136.41 GiB. The public stitcher decodes two windows at a time and feathers 10 ms of overlapping audio. Its memory and speed need a fresh measurement.

## Run the public benchmark

From this checkout, point the command at a running local ComfyUI installation. The first command only prints JSON. The second produces 48 videos, scene metadata and checksums. Use a fresh output directory.

```sh
python benchmarks/run_rld_h3_bench16.py
python benchmarks/run_rld_h3_bench16.py --execute --comfy-root ../.. --out runs
```

For a quick test add `--scene 1 --routes 720`. To run all direct generations without the optional refiner, use `--routes 480 720`. A later `--routes 1080` reads the 480 outputs from the same directory. Keep generated files outside a release tree.

| Route | Actual portrait dimensions | Evidence |
|---|---|---|
| 480P draft | 480 × 864 | Separate 124-frame trial took 6.02 s |
| 720P class | 704 × 1248 | 15.80 s in the speed trial, 16.24 s in the resolution trial |
| RefVSR 2× | 960 × 1728 | 29.81 s refinement alone with a reference |
| 1080P delivery | 1080 × 1920 | Planned scale and center crop after 2×. No measured full-suite time |

![Original input cards in scene order](assets/bench16_cards.png)

These are input cards. Rebuild the sheet with `python benchmarks/run_rld_h3_bench16.py --cards assets/bench16_cards.png`.

The benchmark draws 16 original, unbranded geometric cards locally. It pairs the same card and seed at both generation sizes. RefVSR uses 124-frame windows, pads the last window and restores the source audio. Check boundaries for flicker. The protocol records wall time including file handling and excludes the final media probe. Review speech, hands, transitions and temporal consistency before publishing any clips.

## Reproduce the offline checks

```sh
python -m pip install -e '.[dev]'
python scripts/generate_figures.py
python -m pytest -q
python scripts/audit_sanitize.py
```

The tests use real FFmpeg for fallback, stitching and final canvas checks. They simulate ComfyUI and model execution. See the [flow ablation](assets/figures/fig3_seams.svg) and [edit fidelity](assets/figures/fig4_reshoot.svg) for the underlying engineering tradeoffs.
