# Which part of a four-step video sampler can we remove?

**RLD Research** (RLD TECHNOLOGIES LLC) · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

[中文](hf_blog_zh.md) · [Package and setup](../README.md) · [Measurement table](../assets/measurements.csv)

One frame made the choice clear. At frame **787**, the fifth join of a 58.29-second take, a hard cut produced a jump 4.93 times the local motion. A two-frame dissolve left 3.94×. A three-frame optical-flow radius brought the ratio to 0.88×. The next frame still showed a faint double edge.

A long take asks two questions of a fast generator. How much sampling can we remove before the last prediction sees a different noise level? How much prior context can we carry before the camera starts fighting the actor? We tested both with pi-H3 1.5 on a 96 GB RTX PRO 6000 Blackwell Server Edition. These observations come from historical fixed-camera runs. The public code is an independent implementation, with a new 16-scene replication protocol.

## Keep the last prediction at the trained noise level

The PI-4 adapter stays loaded in both modes. With a video shift of 12 and an audio shift of 3, the scheduler's final scale changes the final nonzero video noise level. Rounded levels from the schedule analysis follow.

| Updates | Final scale | Noise levels at model calls |
|---|---|---|
| 4 | 1/2 | 1.000 → 0.968 → 0.900 → **0.667** |
| 3 | 1/2 | 1.000 → 0.947 → **0.750** |
| 3 | 1/3 | 1.000 → 0.941 → **0.667** |

The last call also supplies the DWD image prediction. Preserving its noise level leaves the middle of the trajectory free to change. This argument says nothing about identical textures across seeds. Use `hq_4step` for direct comparisons on fine detail.

![Measured differences across PI-4 configurations](../assets/figures/fig1_waterfall.png)

At 704 × 1248 and 24 fps, the nominal five-second clip has 124 frames. Reloading weights added 3.10 s. Keeping weights resident gave a 24.72 s four-step reference. Native ComfyUI `BlockSparseAttention` with `spark-attn`, 20% retention, exact sink conditioning and NVENC brought the four-step path to 19.56 s. Three anchored steps took 15.80 s. The full change saved 43.2% of 27.82 s. Against the warm four-step reference it saved 36.1%.

These are observed differences across configurations. The attention and encoding changes were grouped, so we cannot assign the whole 5.16 s to either one. A second short-shot trial in a separate resolution experiment took 16.24 s at the same nominal size. We have no across-scene confidence interval.

## Carry 22 frames and measure every boundary

Each PrefixStream window has 175 frames. Every continuation contributes 153 new frames. After *n* windows the timeline contains **175 + 153(n − 1)** frames. We apply sparse attention before the prefix wrapper and retain image anchors. A three-window render took 78.51 s end to end. The nine-window render took 243.70 s, including stitching, packaging and audio processing.

![Per-window GPU peaks and cumulative time](../assets/figures/fig2_windows.png)

In the long run, per-window GPU peaks stayed between 42.50 and 42.61 GiB. The last five windows each ended at approximately 38.89 GiB. We saw no progressive GPU growth over this run. Host memory rose from 119.74 to 136.41 GiB. The three-window point on the cumulative curve excludes delivery. The 78.51 s measurement came from a different complete run.

For each cut, take eight frames on either side and sample every fourth row and column. Divide the mean absolute RGB change across the cut by the median of the fourteen neighboring changes. A ratio of one indicates ordinary motion. Only seven of eight cuts crossed the 2× activation threshold. Flow uses bidirectional DIS displacement and a smooth interpolation over up to three frames on each side. It preserves frame count.

![Eight cuts under five methods](../assets/figures/fig3_seams.png)

| Method | Mean jump | Maximum | Stitch time | Mean minimum detail retained |
|---|---:|---:|---:|---:|
| Cut | 3.34× | 4.93× | 1.43 s | 62.52% |
| Linear 2 | 2.94× | 4.19× | 2.46 s | 62.52% |
| Linear 4 | 2.97× | 4.14× | 2.38 s | 63.34% |
| Flow 1 | 1.55× | 2.23× | 2.04 s | 66.81% |
| Flow 3 | **0.93×** | **1.47×** | 2.62 s | 65.93% |

The ablation reuses the same decoded caches, before final delivery encoding. Detail retention is the historical local edge-strength measure on a textured prop. Flow 1 retained slightly more detail on average. Flow 3 reduced the worst jump and retained 55.5% at the difficult frame 787, against 35.8% for a cut. The first new frame was already soft before blending. Inspect the next two frames for residual blur. We also heard a dropped phrase near 7.2 s in the long take. A low visual jump score cannot certify speech continuity.

## What survives an edit?

![Time and neighboring decoded fidelity after replacing a window](../assets/figures/fig4_reshoot.png)

| Frames | Edited index | Full → edit | Saved | Earlier / later PSNR |
|---|---:|---:|---:|---:|
| 481 | 1 | 78.51 → 41.80 s | 46.8% | 38.39 / 37.67 dB |
| 1,399 | 4 | 243.70 → 53.82 s | 77.9% | 37.87 / 37.54 dB |

The shorter test compared frames 0–171 and 352–480, away from the changed interval. Cached inputs can remain identical even as output pixels shift under H.264 quantization. Historical ClipBins measured 83.96 and 256.07 MB. Both tests used a middle replacement with latent constraints from both directions.

The public package stores its own ZIP-based ClipBin with AV latents, per-window BT.709 video, PCM, indices and input images. For the first position it uses the next window's first new image as a guide. For a middle position it adds the prior latent context. For a final position it continues from the previous window. The archive and audio path differ from the historical setup, which also normalized loudness in two passes. These edit results require a fresh comparison on the released path. No first- or last-window fidelity numbers are available.

## The camera constraint

A seated presenter exchanging two objects passed. A pair of speakers alternated correctly on native audio, but a single global voice conversion collapsed their distinction. Keep native audio for dialogue. Moving a prop too far sideways still produced visible ghosting. A walk toward the camera produced a 4.23× jump as the first-frame Anchor Sink pulled framing back. Separate such moves into independent shots.

## Resolution and 16-scene GPU replication

In earlier isolated trials, a 480 × 864 draft took 6.02 s and reference-guided TaoMate-RefVSR at 2× added 29.81 s for 960 × 1728, excluding model switching. In `v0.2.0`, we executed the complete **48-output** [public 16-scene suite](../benchmarks/run_rld_h3_bench16.py) on a warm 96 GB RTX PRO 6000 Blackwell Server Edition (14 short 124-frame shots plus 481-frame `prop-swap` and 1,399-frame `long-take` across 480P, 720P, and 1080P RefVSR).

![Public 16-scene replication results across 480P, 720P and 1080P RefVSR](../assets/figures/fig5_bench16.png)

| Route | Delivery canvas | 14 short shots mean (range) | `prop-swap` (481 f) | `long-take` (1,399 f) | Max A/V delta |
|---|---|---:|---:|---:|---:|
| 480P draft | 480 × 864 | **6.54 s** (6.51–6.58 s) | 33.22 s | 101.21 s | 0.67 ms |
| 720P direct | 704 × 1248 | **13.30 s** (13.26–13.34 s) | 66.82 s | 208.56 s | 0.67 ms |
| 1080P RefVSR (2× on 480P) | 1080 × 1920 | **33.31 s** (32.57–33.79 s)* | 126.50 s* | 377.28 s* | 0.67 ms |

*1080P RefVSR times report the refinement and delivery pass alone on top of the 480P input (total two-stage time: 39.85 s short mean, 159.71 s for `prop-swap`, 478.49 s for `long-take`). Because 1080 × 1920 delivery scales the 2× output to 1080 × 1944 and crops 12 rows at top and bottom, this path is a reference-guided upscaling pipeline rather than native 1080P generation. Every run passed `ffprobe` checks for exact frame count, 48 kHz stereo audio, and `<= 0.67 ms` stream duration delta (full table in [measurements_bench16.csv](../assets/measurements_bench16.csv)).

### Findings from 4 fps audiovisual inspection

We inspected all 48 outputs on a 16-scene contact grid and audited 11 clips end-to-end at 4 fps with audio. Every clip rendered cleanly with zero black frames or GPU memory drift (`49.8 / 51.6 / 55.3 GiB` peak across 480P / 720P / 1080P on a warm card). Six representative clips under 2 MB are published in [assets/demos/](../assets/demos/): `portrait-480.mp4`, `portrait-1080.mp4`, `dialogue-720.mp4`, `kitchen-720.mp4`, `pour-1080.mp4`, and `pendulum-1080.mp4`.

Manual audiovisual review also exposed two genuine limitations worth noting before deployment:
- **Unprompted speech on silent human actions**: in `prop-swap-720.mp4` (20.04 s, 3 windows), visual continuity across both seams (7.29 s and 13.67 s) stayed smooth with zero jump or ghosting, but because the prompt omitted a `<d>...</d>` dialogue tag, the model hallucinated unscripted speech over a silent tabletop action. Add explicit dialogue tags or explicit silence constraints when filming human presenters.
- **Abrupt subject cut in macro focus shifts**: in `macro-720.mp4`, instead of smoothly racking focus between two adjacent buttons, the clip cut directly from a coral button to a blue button at 3.0 s. Inspect focus-pull shots frame by frame rather than relying on mid-frame thumbnails.
