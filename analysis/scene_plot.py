"""Plot actual cell assignments and fixed-graph predictions in the same validation frame.
Coordinates, labels, assignments and seed-level predictions come from scene_eval.py.
No point positions are added, displaced, infilled or subsampled for the plots.
"""

from pathlib import Path
import csv
import math
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "mathtext.fontset": "stix",
        "lines.solid_capstyle": "round",
        "text.color": "#142a3c",
    }
)
D = Path(__file__).resolve().parents[1] / "results" / "scenes"
a = np.load(D / "scene3971.npz")
p = a["pts"]
g = a["gt"]
methods = {"B0": "Random", "B2": "FPS", "P2": "P2", "P4": "P4"}
crops = {"Truck": (35, 7, 3, 134), "Person": (-15, -10, 5, 89), "Pole": (2, -5, 17, 380)}
ink = "#132d42"
gtcol = "#b04416"
pointcol = "#879aaa"
ring = "#006d78"


def crop(P, x0, y0):
    return (P[:, 0] >= x0 - 3) & (P[:, 0] < x0 + 3) & (P[:, 1] >= y0 - 3) & (P[:, 1] < y0 + 3)


def view(P, x0, y0, dip=13, az=0):
    x = P[:, 0] - x0
    y = P[:, 1] - y0
    z = P[:, 2]
    d = math.radians(dip)
    h = math.radians(az)
    u = x * math.cos(h) - y * math.sin(h)
    v = (x * math.sin(h) + y * math.cos(h)) * math.sin(d) + z * math.cos(d)
    return u, v


def style(ax, xlim, ylim):
    ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[], aspect="equal")
    ax.set_facecolor("#f9fbfc")
    for s in ax.spines.values():
        s.set(color="#a5b4bf", lw=0.5)


def save(fig, name):
    for suff, dpi in [("_preview", 170), ("", 400)]:
        fig.savefig(
            D / (name + suff + ".png"),
            facecolor="white",
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    plt.close(fig)


def results():
    rows = []
    for title, (x, y, ic, n) in crops.items():
        c = crop(p, x, y)
        data = c & (g == ic)
        assert int(data.sum()) == n and (g[c] >= 0).all()
        for k in methods:
            reps = a[k + "_rep"]
            assignment = a[k + "_map"]
            maj = a[k + "_majority"]
            used = np.unique(assignment[data])
            local = crop(reps, x, y)
            dist = np.linalg.norm(p[data, :3] - reps[assignment[data], :3], axis=1)
            for seed in range(3):
                for mode in ["hard", "soft"]:
                    labels = a[f"{k}_{seed}_{mode}"]
                    tp = int((data & (labels == ic)).sum())
                    fp = int((c & ~data & (labels == ic)).sum())
                    rows.append(
                        dict(
                            classname=title,
                            method=k,
                            x0=x,
                            y0=y,
                            target_points=n,
                            valid_points=int(c.sum()),
                            cells=len(used),
                            local_cells=int(local[used].sum()),
                            all_local_reps=int(local.sum()),
                            assigned_outside=int((~local[assignment[data]]).sum()),
                            median_xyz_m=float(np.median(dist)),
                            majority_matches=int((maj[assignment[data]] == ic).sum()),
                            seed=seed,
                            rule=mode,
                            TP=tp,
                            FN=n - tp,
                            FP=fp,
                            vegetation_FP=int((c & (g == 14) & (labels == ic)).sum()),
                            local_IoU=100 * tp / (n + fp),
                        )
                    )
    with (D / "scene_crops.csv").open("w", encoding="utf-8", newline="") as f:
        t = csv.DictWriter(f, fieldnames=list(rows[0]))
        t.writeheader()
        t.writerows(rows)
    return rows


results()
fig, ax = plt.subplots(4, 3, figsize=(5.65, 5.88))
fig.subplots_adjust(left=0.087, right=0.995, bottom=0.12, top=0.915, wspace=0.036, hspace=0.048)
for j, (title, (x, y, ic, n)) in enumerate(crops.items()):
    c = crop(p, x, y)
    data = c & (g == ic)
    u, v = view(p, x, y)
    for i, (k, label) in enumerate(methods.items()):
        pane = ax[i, j]
        style(pane, (-3.1, 3.1), (-2.84, 2.05))
        pane.scatter(
            u[c & ~data],
            v[c & ~data],
            s=[1.25, 0.59, 0.19][j],
            c=pointcol,
            linewidths=0,
            alpha=[0.84, 0.82, 0.48][j],
        )
        pane.scatter(u[data], v[data], s=[2.4, 2.9, 0.8][j], c=gtcol, linewidths=0, zorder=3)
        r = a[k + "_rep"]
        h = a[k + "_map"]
        idx = np.unique(h[data])
        local = crop(r, x, y)
        used = idx[local[idx]]
        ru, rv = view(r[used], x, y)
        pane.scatter(ru, rv, s=24, facecolor="none", edgecolor="white", linewidths=1.8, zorder=4)
        pane.scatter(ru, rv, s=24, facecolor="none", edgecolor=ring, linewidths=0.96, zorder=5)
        pane.text(
            0.955,
            0.919,
            f"{len(used)} / {len(idx)}",
            ha="right",
            va="top",
            transform=pane.transAxes,
            fontsize=8.9,
            color=ink,
            bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.96},
        )
        if i == 0:
            pane.set_title(f"{title} ({n})", size=10.5, pad=4, weight="bold", color=ink)
        if j == 0:
            pane.text(
                -0.105,
                0.50,
                label,
                color=ink,
                rotation=90,
                fontsize=10.5,
                fontweight="bold",
                va="center",
                ha="center",
                transform=pane.transAxes,
            )
ps = [
    Line2D([], [], marker="o", color=co, ms=m, ls="", label=lbl, markerfacecolor=fill)
    for co, m, lbl, fill in [
        (gtcol, 4, "Target points", gtcol),
        (pointcol, 4, "Other points", pointcol),
        (ring, 5.5, "Assigned representatives", "white"),
    ]
]
fig.legend(
    handles=ps,
    loc="lower center",
    bbox_to_anchor=(0.525, 0.038),
    frameon=False,
    ncol=3,
    handletextpad=0.2,
    handlelength=1.1,
    columnspacing=1,
    fontsize=9.5,
)
fig.text(
    0.525,
    0.015,
    "Representatives linked to the target points (inside the window / total)",
    ha="center",
    fontsize=9,
)
save(fig, "assignments")
fig, ax = plt.subplots(2, 2, figsize=(5.61, 4.13))
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.14, top=0.935, wspace=0.08, hspace=0.28)
x, y, ic, n = crops["Pole"]
local = crop(p, x, y)
u, v = view(p, x, y, dip=22, az=-10)
colors = ["#006e63", "#bc4712", "#6041b1"]
for i, (k, label) in enumerate(methods.items()):
    pane = ax.flat[i]
    pred = a[f"{k}_0_hard"]
    tp = local & (g == ic) & (pred == ic)
    fp = local & (g != ic) & (pred == ic)
    fn = local & (g == ic) & (pred != ic)
    bg = local & ~(tp | fp | fn)
    style(pane, (-2.56, 1.70), (-1.95, 0.58))
    pane.scatter(u[bg], v[bg], s=0.45, c="#97a9b6", alpha=0.4, lw=0)
    for mask, color, marker, s in [
        (fp, colors[1], "x", 3.4),
        (fn, colors[2], "s", 2.1),
        (tp, colors[0], "o", 2.5),
    ]:
        assert (
            np.min(u[mask], initial=0) > -2.56
            and np.max(u[mask], initial=0) < 1.70
            and np.min(v[mask], initial=0) > -1.95
            and np.max(v[mask], initial=0) < 0.58
        ), (k, mask.sum(), u[mask].min(), u[mask].max(), v[mask].min(), v[mask].max())
        pane.scatter(u[mask], v[mask], s=s, c=color, lw=0.52 if marker == "x" else 0, marker=marker)
    pane.set_title(label, fontsize=10.5, fontweight="bold", color=ink, pad=2.6)
    for rr, (ab, value) in enumerate([("TP", tp.sum()), ("FP", fp.sum()), ("FN", fn.sum())]):
        pane.text(
            0.785,
            0.929 - rr * 0.106,
            ab,
            transform=pane.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
            color=ink,
        )
        pane.text(
            0.967,
            0.929 - rr * 0.106,
            str(value),
            transform=pane.transAxes,
            ha="right",
            va="top",
            fontsize=9.2,
            color=ink,
        )
fig.legend(
    handles=[
        Line2D([], [], color=c, marker=mk, ls="", ms=4.7, label=lab)
        for c, mk, lab in zip(
            colors, ["o", "x", "s"], ["Correct pole (TP)", "False pole (FP)", "Missed pole (FN)"]
        )
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.008),
    frameon=False,
    fontsize=9.5,
    ncol=3,
    columnspacing=1.4,
    handletextpad=0.24,
    handlelength=1.1,
)
save(fig, "pole_errors")
