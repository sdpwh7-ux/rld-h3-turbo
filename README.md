# RLD H3 Turbo

**RLD Research** (RLD TECHNOLOGIES LLC) · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

**Three sampling steps for pi-H3 1.5. One editable timeline for a fixed camera.** Generate a short audiovisual shot with MiniMax-H3 in ComfyUI, extend it with PrefixStream, or replace a single window on a different machine.

[Research note](docs/hf_blog_en.md) · [中文技术报告](docs/hf_blog_zh.md) · [Measurements](assets/measurements.csv) · [48-clip Bench16 CSV](assets/measurements_bench16.csv) · [16-scene protocol](benchmarks/run_rld_h3_bench16.py) · [Offline checks](docs/offline_checks.md) · [MIT](LICENSE)

A 124-frame shot at 704 × 1248 took **15.80 s** with a warm three-step sampler on a 96 GB RTX PRO 6000 Blackwell Server Edition. The four-step PI-4 reference took **27.82 s** with a reload and **24.72 s** warm. That gives **1.76×** and **1.56×** respectively. Neither comparison establishes a general 2× speedup.

In `v0.2.0`, we completed the full **48-output public 16-scene replication** on warm 96 GB RTX PRO 6000 Blackwell hardware across 480P, 720P, and 1080P RefVSR. Across all 14 short shots (124 frames, 5.17 s), warm three-step generation averaged **6.54 s** at 480 × 864 and **13.30 s** at 704 × 1248, while 2× TaoMate-RefVSR delivery to 1080 × 1920 averaged **33.31 s** for refinement alone (**39.85 s** end to end). All 48 clips verified at exact frame counts with 48 kHz stereo audio (`av_delta <= 0.67 ms`). Six copyright-free compressed demo clips (`< 2 MB` each) and the full 48-row CSV are bundled below. No weights, recorded voices or external media are bundled.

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

| Route | Actual portrait dimensions | 14 short shots (124 f) | `prop-swap` (481 f / 20.04 s) | `long-take` (1,399 f / 58.29 s) | Peak GPU memory* |
|---|---|---:|---:|---:|---:|
| 480P draft | 480 × 864 | **6.54 s** (6.51–6.58 s) | **33.22 s** | **101.21 s** | 49.80 GiB |
| 720P direct | 704 × 1248 | **13.30 s** (13.26–13.34 s) | **66.82 s** | **208.56 s** | 51.62 GiB |
| 1080P RefVSR (2× on 480P) | 1080 × 1920 | **33.31 s** refiner / 39.85 s total | **126.50 s** refiner / 159.71 s total | **377.28 s** refiner / 478.49 s total | 55.35 GiB |

*Measured on a 96 GB RTX PRO 6000 Blackwell with warm sidecar weights resident (~47.9 GiB idle baseline); peak GPU memory stayed flat across all 48 outputs with zero upward drift. Full per-scene numbers and SHA-256 digests are in [assets/measurements_bench16.csv](assets/measurements_bench16.csv).

![Public 16-scene replication results across 480P, 720P and 1080P RefVSR](assets/figures/fig5_bench16.png)

### Verified public demo clips

All six clips below were generated from the unbranded geometric cards in `run_rld_h3_bench16.py`, verified frame-by-frame with audio at 4 fps, and compressed under 2 MB with BT.709 H.264 and 48 kHz stereo AAC:

| Clip | Route & size | Measured wall time | Notes from 4 fps audiovisual review |
|---|---|---:|---|
| [portrait-480.mp4](assets/demos/portrait-480.mp4) | 480 × 864 · 591 KB | 6.56 s | Synced English speech and lighting shift; draft baseline for RefVSR comparison |
| [portrait-1080.mp4](assets/demos/portrait-1080.mp4) | 1080 × 1920 · 1.5 MB | 33.21 s refiner (39.77 s total) | Paired RefVSR output on `portrait-480`; sharper paper edges, eyes and frames with stable audio sync |
| [dialogue-720.mp4](assets/demos/dialogue-720.mp4) | 704 × 1248 · 484 KB | 13.31 s | Two seated speakers alternating native English dialogue ("Ready?" / "Ready.") with clean separation |
| [kitchen-720.mp4](assets/demos/kitchen-720.mp4) | 704 × 1248 · 1.4 MB | 13.31 s | Overhead two-hand dough rolling with synchronized foley audio and stable five-finger geometry |
| [pour-1080.mp4](assets/demos/pour-1080.mp4) | 1080 × 1920 · 1.4 MB | 33.33 s refiner (39.86 s total) | Clear glass refraction, rising bubbles and synchronized water pouring audio |
| [pendulum-1080.mp4](assets/demos/pendulum-1080.mp4) | 1080 × 1920 · 730 KB | 32.92 s refiner (39.43 s total) | Damped brass pendulum motion with crisp thin string and zero double-edge ghosting |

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
