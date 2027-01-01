"""Rebuild four publication figures using only the released measurements."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"
OUT = ASSETS / "figures"
INK, BLUE, TEAL, SOFT, MUTED = "#142b42", "#3268ad", "#007f77", "#e2ecf3", "#496079"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": SOFT, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
                     "ytick.major.size": 0, "svg.fonttype": "none", "svg.hashsalt": "rld-h3"})
with (ASSETS / "measurements.csv").open() as f:
    rows = list(csv.DictReader(f))


def data(study, column):
    return np.array([float(r[column]) for r in rows if r["study"] == study])


def page(number, title, sub):
    fig = plt.figure(figsize=(10.5, 5.25))
    fig.text(.06, .925, f"RLD RESEARCH     /     PI-H3 1.5                                      FIG. 0{number}     /     BLACKWELL 96 GB",
             color=TEAL, weight="bold", fontsize=10)
    fig.text(.058, .823, title, weight="bold", fontsize=19)
    fig.text(.06, .764, sub, color=MUTED)
    return fig


def save(fig, name, note):
    fig.text(.06, .045, note, fontsize=9, color=MUTED)
    OUT.mkdir(exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, metadata={"Date": None} if ext == "svg" else {})
    svg = OUT / f"{name}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def latency():
    t = data("shot720", "wall_s")
    fig = page(1, f"Five-second shot   /   {t[0]/t[-1]:.2f}× throughput",
               "704 × 1248   ·   124 frames   ·   Measured wall time in seconds   ·   PI-4 adapter throughout")
    ax = fig.add_axes([.1, .22, .85, .46])
    ax.grid(axis="y", color=SOFT)
    for i in range(5):
        lo, hi = (0, t[0 if i == 0 else -1]) if i in (0, 4) else (t[i], t[i-1])
        color = INK if i == 0 else TEAL if i == 4 else BLUE
        ax.bar(i, hi-lo, bottom=lo, width=.68, color=color)
        ax.text(i, hi+1.1, f"{hi:.2f} s" if not lo else f"−{hi-lo:.2f}", ha="center",
                weight="bold", color=color, fontsize=12)
        if i < 4:
            ax.plot([i+.34, i+.66], [t[i]]*2, color=MUTED, ls="--", lw=1)
    ax.set(ylim=(0, 34), yticks=range(0, 31, 5), xticks=range(5),
           xticklabels=["PI-4\nreload", "Keep weights\nresident", "Native Spark\n+ NVENC", "3 steps\nscale 1/3", "Turbo\nwarm"])
    save(fig, "fig1_waterfall", "Differences between recorded runs. The native attention and encoding change is grouped. Warm PI-4 took 24.72 s.")


def stream():
    fig = page(2, "Nine windows on one GPU", "Cumulative window time and per-window GPU memory   ·   22 frames of overlap   ·   24 fps")
    x = data("window720", "frames") / 24
    y = np.cumsum(data("window720", "wall_s"))
    peaks = data("window720", "peak_gib")
    for j, (label, values, ylim, color) in enumerate([
            ("Cumulative window time (s)", y, (0, 265), BLUE),
            ("Peak GPU memory (GiB)", peaks, (38, 47), TEAL)]):
        ax = fig.add_axes([.10+.475*j, .22, .37, .425])
        ax.set_title(label, fontsize=11, weight="bold", loc="left", pad=12)
        ax.grid(axis="y", color=SOFT)
        ax.plot(x, values, "o-", color=color, lw=2.3, ms=5)
        ax.set(xlim=(3, 63), ylim=ylim, xticks=[10, 20, 30, 40, 50, 60], xlabel="Video duration (s)")
        ax.xaxis.labelpad = 8
        if j:
            ax.text(32, 43.5, f"{peaks.min():.2f}–{peaks.max()+1e-8:.2f} GiB", ha="center", color=color, weight="bold")
            ax.text(32, 39, "Expanded vertical scale", ha="center", color=MUTED, fontsize=9)
        else:
            for k in (2, 8):
                ax.text(x[k]-2, y[k]+9, f"{y[k]:.1f}", ha="right", color=color, weight="bold")
    t = data("stream720", "wall_s")
    save(fig, "fig2_windows", f"Separate end-to-end runs   /   20.04 s in {t[0]:.2f} s and 58.29 s in {t[1]:.2f} s. Host memory peaked at 136.41 GiB.")


def seams():
    fig = page(3, "Where the cut becomes visible", "Full-frame jump relative to local motion   ·   Lower is better   ·   Same eight cuts, no new sampling")
    ax = fig.add_axes([.174, .205, .728, .43])
    frames = np.arange(175, 1399, 153)
    values = np.column_stack([data("seams720", f"seam{i}") for i in frames])
    cmap = LinearSegmentedColormap.from_list("motion", ["#d2f2e9", "#f2f5f6", "#7597bd", INK])
    ax.imshow(values, cmap=cmap, aspect="auto", vmin=.45, vmax=5)
    ax.set_xticks(range(8), frames)
    ax.set_yticks(range(5), ["Flow 3", "Flow 1", "Cut", "Linear 2", "Linear 4"])
    ax.set_xlabel("First frame after overlap removal")
    ax.xaxis.labelpad = 8
    ax.spines["bottom"].set_visible(False)
    for (r, c), value in np.ndenumerate(values):
        ax.text(c, r, f"{value:.2f}", ha="center", va="center", color="white" if value > 3.35 else INK)
    for r, avg in enumerate(data("seams720", "mean_jump")):
        ax.text(7.98, r, f"{avg:.2f}", ha="center", va="center", weight="bold", color=TEAL if not r else INK)
    ax.text(7.98, -.88, "Mean", weight="bold", ha="center")
    save(fig, "fig3_seams", "1.00 = typical adjacent-frame change. Flow activates at 2.00×. Mean ratios use the recorded aggregate before display rounding.")


def reshoot():
    fig = page(4, "A single replacement in the middle", "Before and after refer to untouched ranges on either side of the edited window   ·   PSNR in dB")
    ax = fig.add_axes([.135, .24, .34, .385])
    ax.set_title("Decoded fidelity (dB)", loc="left", weight="bold", fontsize=11, pad=16)
    full, edit = data("stream720", "wall_s"), data("reshoot720", "wall_s")
    for i, key in enumerate(("before_db", "after_db")):
        v = data("reshoot720", key)
        y = np.array([1., 0.]) + (.13 if i == 0 else -.13)
        color = TEAL if i == 0 else BLUE
        ax.scatter(v, y, color=color, s=55)
        for x, pos in zip(v, y):
            ax.text(x+.065, pos, f"{x:.2f}", va="center", color=color, weight="bold")
    ax.grid(axis="x", color=SOFT)
    ax.set(xlim=(37.25, 38.88), xticks=[37.5, 38, 38.5], yticks=[1, 0],
           yticklabels=["20.04 s", "58.29 s"], ylim=(-.4, 1.4))
    ax.legend(["Before", "After"], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.14))
    ax = fig.add_axes([.56, .24, .385, .385])
    ax.set_title("Wall time (s)", loc="left", weight="bold", fontsize=11, pad=16)
    for y, original, revised in zip([1, 0], full, edit):
        ax.barh(y, original, height=.42, color=SOFT)
        ax.barh(y, revised, height=.42, color=TEAL)
        ax.text(4, y, f"{revised:.1f}", va="center", weight="bold", color="white", fontsize=9)
        ax.text(original+5, y, f"{original:.1f}", va="center")
        ax.text(0, y+.29, f"{100*(1-revised/original):.1f}% saved", weight="bold", color=TEAL)
    ax.set(xlim=(0, 290), ylim=(-.4, 1.4), yticks=[], xticks=range(0, 251, 50))
    ax.set_xlabel("Edit (teal) within full render time")
    ax.xaxis.labelpad = 8
    save(fig, "fig4_reshoot", "Historical middle edits, zero-based indices 1 and 4. Cache reuse preserves inputs. Re-encoding and boundary blending can change pixels.")


def bench16():
    with (ASSETS / "measurements_bench16.csv").open() as f:
        brows = list(csv.DictReader(f))
    fig = page(5, "Public 16-scene replication   /   48 outputs",
               "480 × 864 draft   ·   704 × 1248 direct   ·   1080 × 1920 RefVSR (2× on 480P)   ·   Warm wall time in seconds")
    # Left panel: 14 short shots (124 frames, 5.17 s) across 3 routes
    ax = fig.add_axes([.085, .23, .38, .42])
    ax.set_title("14 short shots (124 frames / 5.17 s)", loc="left", weight="bold", fontsize=11, pad=12)
    ax.grid(axis="y", color=SOFT)
    routes = [(480, "480P\ndraft", TEAL), (720, "720P\ndirect", BLUE), (1080, "1080P\nRefVSR*", INK)]
    for i, (rt, _, col) in enumerate(routes):
        vals = np.array([float(r["seconds"]) for r in brows if int(r["route"]) == rt and int(r["frames"]) == 124])
        mean = vals.mean()
        ax.bar(i, mean, width=.56, color=col, alpha=.92)
        ax.errorbar(i, mean, yerr=[[mean - vals.min()], [vals.max() - mean]], fmt="none", ecolor=INK, elinewidth=1.4, capsize=4)
        ax.text(i, vals.max() + 1.4, f"{mean:.2f} s\n({vals.min():.2f}–{vals.max():.2f})", ha="center", va="bottom", fontsize=9, weight="bold", color=col)
    ax.set(ylim=(0, 44), yticks=range(0, 45, 10), xticks=range(3), xticklabels=[r[1] for r in routes])
    ax.set_ylabel("Wall time (s)")

    # Right panel: multi-window long takes (481f and 1,399f) across 3 routes
    ax2 = fig.add_axes([.555, .23, .395, .42])
    ax2.set_title("Multi-window long takes (PrefixStream / RefVSR)", loc="left", weight="bold", fontsize=11, pad=12)
    ax2.grid(axis="y", color=SOFT)
    scenes = [("prop-swap", "prop-swap\n481 f (20.04 s)"), ("long-take", "long-take\n1,399 f (58.29 s)")]
    x = np.arange(len(scenes))
    w = 0.24
    for j, (rt, lbl, col) in enumerate([(480, "480P", TEAL), (720, "720P", BLUE), (1080, "1080P RefVSR*", INK)]):
        vals = [float(next(r["seconds"] for r in brows if int(r["route"]) == rt and r["scene"] == sc)) for sc, _ in scenes]
        pos = x + (j - 1) * w
        ax2.bar(pos, vals, width=w * 0.9, color=col, label=lbl)
        for px, v in zip(pos, vals):
            ax2.text(px, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, weight="bold", color=col)
    ax2.set(ylim=(0, 440), yticks=range(0, 450, 100), xticks=x, xticklabels=[s[1] for s in scenes])
    ax2.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    save(fig, "fig5_bench16", "*1080P RefVSR = refinement pass on 480P input (total: 39.85 s short, 159.7 s 20 s, 478.5 s 58 s). 48/48 verified: 48 kHz, av_delta <= 0.67 ms.")


if __name__ == "__main__":
    latency()
    stream()
    seams()
    reshoot()
    bench16()
