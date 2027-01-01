# Release and GPU replication checks

RLD Research · 2027-01-01 · v0.2.0 · macOS arm64 offline checks + 96 GB Blackwell GPU replication

| Check | Outcome |
|---|---|
| Editable install and independent wheel installation | Both installed cleanly in an isolated Python 3.12 virtual environment. |
| Test suite | Full `pytest` suite passes with local FFmpeg and ffprobe, including 48-row Bench16 CSV validation and 6 demo MP4 stream checks. |
| Audio and video | Software encoding, actual RGB decoding, and 1080 × 1920 delivery checks passed. All 48 GPU benchmark clips verified at exact frame counts, 48 kHz stereo AAC, and `<= 0.67 ms` stream duration delta. |
| ClipBin | Simulated first, middle and last edits crossed independent directory roots, called the sampler once per edit and preserved all other media bytes. Corruption and unsafe member paths were rejected. |
| Figures | Five SVG files parsed. All five PNG files measured 3150 × 1575 at 300 dpi. |
| Public 16-scene GPU replication | All 48/48 outputs completed on a warm 96 GB RTX PRO 6000 Blackwell (`480P` short mean 6.54 s, `720P` short mean 13.30 s, `1080P RefVSR` short refiner mean 33.31 s). Full 16-scene contact grid and 11 clips inspected at 4 fps with audio; 6 compressed `< 2 MB` demos bundled in `assets/demos/`. |
| Release scan | `scripts/audit_sanitize.py` reports zero flagged private identifiers, emoji, stock phrases, oversized files (`< 2 MB` for `assets/demos/*.mp4`, `< 1 MB` elsewhere), or unrecognized files. |

## Notes on GPU replication scope

The 48-output benchmark was executed against a live ComfyUI v0.50.0 server with warm Singularity V3, PI-4 adapter, PrefixStream v2.10.0, and TaoMate-RefVSR weights. Independent portable `.clipbin` cross-machine first/last-window reshoot fidelity remains a separate follow-up measurement.
