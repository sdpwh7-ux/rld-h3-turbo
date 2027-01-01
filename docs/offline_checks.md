# Offline release checks

RLD Research · 2026-12-31 · macOS arm64 · CPython 3.12

| Check | Outcome |
|---|---|
| Editable install and independent wheel installation | Both installed from local resources. The wheel imported four presets and two custom nodes outside the source directory. |
| Test suite | 38 passed with local FFmpeg and ffprobe. The graph server, model tensors, unavailable NVENC backend and refinement model were simulated. |
| Audio and video | Software encoding and actual RGB decoding passed. Three windows yielded 481 frames with 48 kHz stereo and under 1 ms stream duration difference. A 131-frame delivery test preserved the frame count at 1080 × 1920. |
| ClipBin | Simulated first, middle and last edits crossed independent directory roots, called the sampler once per edit and preserved all other media bytes. Corruption and unsafe member paths were rejected. |
| Figures | Four SVG files parsed. All four PNG files measured 3150 × 1575 at 300 dpi. Rebuilding in the same environment reproduced all eight file hashes and the input sheet hash. |
| Public inputs | The offline plan contained 16 distinct scene names across three routes. No external media was fetched. |
| Release scan | Zero flagged private identifiers, emoji, stock phrases, files at or above 1 MB or unrecognized files. |

## Still to measure

Test the actual ComfyUI schemas, model loading, NVENC, prefix handoff and edits on compatible GPU hardware. Record raw outputs and inspect each boundary, including in the refined long takes. The historical values in the [CSV](../assets/measurements.csv) are comparison points. No results from these local checks measure model speed or visual quality.

For capacity planning, a 720P-only pass has a historical time proxy of 14 × 15.80 + 78.51 + 243.70 seconds, roughly nine minutes before overhead. All three routes add 14 short drafts, two longer drafts and 30 refinement windows. Allow approximately 35–50 minutes on a warm 96 GB Blackwell with all weights present. This estimate includes a margin for model changes and encoding. It excludes installation, retries and manual review. The long draft and windowed refinement costs remain unmeasured.
