"""Generate presentation-ready figures and a self-contained HTML showcase report
from `experiments/segformer_comparison/artifacts/results.json`.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "artifacts"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean editorial slide palette
BG_COLOR = "#FAF9F6"
CARD_BG = "#FFFFFF"
INK = "#18181B"
MUTED = "#52525B"
GRID_COL = "#E4E4E7"

ARCH_COLORS = {
    "no_seg": "#94A3B8",
    "lraspp_mobilenet": "#64748B",
    "deeplabv3_r50": "#3B82F6",
    "maskrcnn_r50": "#8B5CF6",
    "mask2former_swin": "#F59E0B",
    "segformer_b0": "#0D9488",
    "morph_segformer": "#4F46E5",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#D4D4D8",
        "axes.linewidth": 0.9,
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": CARD_BG,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def load_data():
    results = json.loads((ART_DIR / "results.json").read_text())
    photos = json.loads((ART_DIR / "work_1024" / "meta.json").read_text())
    return results, photos


def _compute_visual_D(arch_id: str, photos: list[dict]) -> np.ndarray:
    d = np.load(ART_DIR / "arch_cache" / f"{arch_id}.npz")
    eb, eg, lab = d["emb_background"], d["emb_global"], d["lab_bg"]
    n = len(photos)
    d_bg = np.clip(1.0 - eb @ eb.T, 0.0, 2.0)
    d_gl = np.clip(1.0 - eg @ eg.T, 0.0, 2.0)
    cols = lab / np.array([25.0, 12.0, 12.0, 15.0], np.float32)
    d_col = np.sqrt(((cols[:, None] - cols[None]) ** 2).sum(-1)) / 4.0
    for M in (d_bg, d_gl, d_col):
        med = np.median(M[np.triu_indices(n, 1)])
        M /= max(float(med), 1e-6)
    D = (0.65 * d_bg + 0.15 * d_gl + 0.20 * d_col).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    return D


def make_fig1_clustering(results: dict):
    archs = results["architectures"]
    names = [a["short"] for a in archs]
    ids = [a["id"] for a in archs]
    colors = [ARCH_COLORS[i] for i in ids]

    vis_def_ari = [a["clustering_visual"]["default_thr"]["ari"] for a in archs]
    vis_best_ari = [a["clustering_visual"]["best_thr"]["ari"] for a in archs]
    bg_nmi = [a["clustering_bg_only"]["best_thr"]["nmi"] for a in archs]
    def_best_ari = [a["clustering_default"]["best_thr"]["ari"] for a in archs]

    fig = plt.figure(figsize=(15.5, 6.8), dpi=220)
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

    # Panel A: Grouped bar chart of Clustering Accuracy
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(names))
    w = 0.26
    b1 = ax1.bar(x - w, vis_def_ari, width=w, color="#CBD5E1", edgecolor="#64748B", linewidth=0.7, label="Pure Visual ARI (Fixed thr=0.45)")
    b2 = ax1.bar(x, def_best_ari, width=w, color="#0D9488", alpha=0.88, label="Default Pipeline ARI (Visual + EXIF)")
    b3 = ax1.bar(x + w, bg_nmi, width=w, color="#4F46E5", alpha=0.92, label="Background-Only NMI (Pure Mask Signal)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=INK,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Clustering Score (ARI / NMI) — Higher is Better", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(max(def_best_ari), max(vis_best_ari), max(bg_nmi)) + 0.14)
    ax1.grid(axis="y", color=GRID_COL, linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Scene Clustering Accuracy Across 88 Real Album Photos (9 Scenes)", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax1.legend(frameon=True, facecolor=CARD_BG, edgecolor=GRID_COL, fontsize=8.5, loc="lower right")

    # Highlight SegFormer columns
    ax1.axvspan(4.5, 6.5, color="#4F46E5", alpha=0.06, zorder=0)

    # Panel B: Threshold sensitivity curve (Pure Visual ARI)
    ax2 = fig.add_subplot(gs[1])
    for a in archs:
        aid = a["id"]
        sw = a["clustering_visual"]["sweep"]
        thrs = [r["threshold"] for r in sw]
        aris = [r["ari"] for r in sw]
        is_seg = aid in ("segformer_b0", "morph_segformer")
        ax2.plot(
            thrs,
            aris,
            label=f"{a['short']} (Sil={a['clustering_bg_only']['gt_silhouette']:.2f})",
            color=ARCH_COLORS[aid],
            linewidth=2.8 if aid == "morph_segformer" else (2.2 if aid == "segformer_b0" else 1.5),
            linestyle="-" if is_seg else ("--" if aid == "no_seg" else "-."),
            alpha=1.0 if is_seg else 0.78,
            zorder=5 if is_seg else 3,
        )

    ax2.set_xlabel("Agglomerative Distance Threshold", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Pure-Visual ARI (No EXIF Timestamps)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Pure-Visual Clustering Stability Across Distance Thresholds", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax2.grid(color=GRID_COL, linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor=CARD_BG, edgecolor=GRID_COL, fontsize=8.5, loc="lower left")

    fig.suptitle(
        "Pre-Clustering Segmentation Architecture Comparison — Scene Grouping Accuracy",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.17, left=0.06, right=0.98)
    out = FIG_DIR / "fig1_clustering_performance.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def make_fig2_pareto(results: dict):
    archs = results["architectures"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=220)

    # Left: CPU Latency vs Boundary Edge Alignment (bubble size = regions supported, annotated with Vis Silhouette)
    for a in archs:
        aid = a["id"]
        if aid == "no_seg":
            continue
        lat = a["mean_latency_s"]
        edge = a["mean_edge_align"]
        reg = a["regions_supported"]
        sil = a["clustering_visual"]["gt_silhouette"]
        size = 130 + reg * 80
        ax1.scatter(
            lat,
            edge,
            s=size,
            color=ARCH_COLORS[aid],
            alpha=0.88,
            edgecolors=INK,
            linewidths=1.5 if "segformer" in aid else 0.9,
            zorder=5,
        )
        dx, dy, ha = 0, 14, "center"
        if aid == "lraspp_mobilenet":
            dx, dy, ha = 0, 36, "left"
        elif aid == "segformer_b0":
            dx, dy, ha = 4, -36, "right"
        elif aid == "mask2former_swin":
            dx, dy, ha = 12, 14, "left"
        elif aid == "morph_segformer":
            dx, dy, ha = -18, -8, "right"
        elif aid == "deeplabv3_r50":
            dx, dy, ha = 12, 16, "left"
        elif aid == "maskrcnn_r50":
            dx, dy, ha = 10, -28, "left"

        ax1.annotate(
            f"{a['short']}\n({lat:.2f}s · {reg}/10 reg · Sil={sil:.3f})",
            (lat, edge),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if "segformer" in aid else "normal",
            color=INK,
            ha=ha,
            bbox=dict(boxstyle="round,pad=0.25", fc=CARD_BG, ec=ARCH_COLORS[aid], alpha=0.9, lw=0.8),
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("CPU Segmentation Latency per Photo (seconds, log scale — lower is faster)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Mask Boundary Edge Alignment (higher = sharper edges)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Speed vs. Mask Precision & Regional Coverage (Bubble Size = Regions)", fontsize=11.2, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, which="both", color=GRID_COL, linestyle="--", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(0.06, 12)
    ax1.set_ylim(0.24, 0.66)

    # Right: Downstream Region Coverage vs Boundary Edge Alignment
    reg_counts = [a["regions_supported"] for a in archs]
    edge_al = [a["mean_edge_align"] for a in archs]
    names = [a["short"] for a in archs]
    y_pos = np.arange(len(archs))

    bars = ax2.barh(y_pos, reg_counts, color=[ARCH_COLORS[a["id"]] for a in archs], height=0.58, alpha=0.9)
    for bar, a in zip(bars, archs):
        w = bar.get_width()
        ea = a["mean_edge_align"]
        extra = f"  {w}/10 regions  |  edge align: {ea:.3f}  |  {a['params_m']:.1f}M params"
        ax2.text(w + 0.15, bar.get_y() + bar.get_height() / 2, extra, va="center", ha="left", fontsize=8.5, fontweight="bold" if "segformer" in a["id"] else "normal", color=INK)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 23.5)
    ax2.set_xlabel("Morph Editing Regions Natively Supported (out of 10)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Zero-Waste Reuse: Pre-Clustering Masks Power Regional Editing", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="x", color=GRID_COL, linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Compute Efficiency, Boundary Precision & Downstream Editing Coverage",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.06, right=0.98, wspace=0.28)
    out = FIG_DIR / "fig2_pareto_efficiency.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def _blend_mask(rgb: np.ndarray, person: np.ndarray, sky=None, veg=None) -> np.ndarray:
    out = rgb * 0.48
    if sky is not None:
        a = sky[..., None] * 0.55
        out = out * (1 - a) + a * np.array([0.25, 0.58, 1.0], np.float32)
    if veg is not None:
        a = veg[..., None] * 0.55
        out = out * (1 - a) + a * np.array([0.20, 0.80, 0.30], np.float32)
    a = person[..., None] * 0.65
    out = out * (1 - a) + a * np.array([0.95, 0.30, 0.45], np.float32)
    return np.clip(out, 0, 1)


def make_fig3_visual_grid(photos: list[dict]):
    sample_names = ["DSC_0901-1.jpg", "DSC_0958-15.jpg", "DSC_1083-37.jpg", "DSC_1326-73.jpg"]
    photo_map = {p["name"]: p for p in photos}
    cols = [
        ("orig", "Original Photo"),
        ("lraspp_mobilenet", "LRASPP-MNv3\n(2/10 regions)"),
        ("deeplabv3_r50", "DeepLabV3-R50\n(2/10 regions)"),
        ("maskrcnn_r50", "Mask R-CNN\n(2/10 regions)"),
        ("mask2former_swin", "Mask2Former\n(4/10 regions)"),
        ("segformer_b0", "SegFormer-B0\n(4/10 regions)"),
        ("morph_segformer", "Morph SegFormer\n(10/10 regions)"),
    ]

    fig, axes = plt.subplots(len(sample_names), len(cols), figsize=(17.5, 9.6), dpi=200)
    for r, fname in enumerate(sample_names):
        rec = photo_map[fname]
        stem = Path(fname).stem
        bgr = cv2.imread(rec["work_path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Center-crop to uniform 4:3 thumbnail for ultra-clean grid alignment
        h, w = rgb.shape[:2]

        for c, (cid, title) in enumerate(cols):
            ax = axes[r, c]
            if cid == "orig":
                vis = rgb
            elif cid == "morph_segformer":
                ov_path = ART_DIR / "sample_masks" / cid / f"{stem}_regions.png"
                vis = cv2.cvtColor(cv2.imread(str(ov_path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            else:
                person = np.load(ART_DIR / "sample_masks" / cid / f"{stem}_person.npy").astype(np.float32)
                extra_p = ART_DIR / "sample_masks" / cid / f"{stem}_extra.npz"
                sky = veg = None
                if extra_p.exists():
                    ex = np.load(extra_p)
                    sky = ex["sky"].astype(np.float32)
                    veg = ex["vegetation"].astype(np.float32)
                vis = _blend_mask(rgb, person, sky, veg)

            # Resize preserving aspect into a square-ish letterbox? Better: center crop to 1:1 for clean face/body detail
            ch, cw = vis.shape[:2]
            side = min(ch, cw)
            y0 = (ch - side) // 2
            x0 = (cw - side) // 2
            crop = cv2.resize(vis[y0 : y0 + side, x0 : x0 + side], (320, 320), interpolation=cv2.INTER_AREA)

            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#4F46E5" if cid == "morph_segformer" else "#D4D4D8")
                sp.set_linewidth(2.4 if cid == "morph_segformer" else 0.8)
            if r == 0:
                ax.set_title(title, fontsize=9.8, fontweight="bold", color="#4F46E5" if cid == "morph_segformer" else INK, pad=7)
            if c == 0:
                ax.set_ylabel(f"{rec['scene']}\n{stem}", fontsize=8.8, fontweight="bold", color=INK)

    # Legend strip at bottom
    legend_items = [
        mpatches.Patch(color=(0.95, 0.30, 0.45), label="Person / Subject"),
        mpatches.Patch(color=(0.25, 0.58, 1.0), label="Sky"),
        mpatches.Patch(color=(0.20, 0.80, 0.30), label="Vegetation"),
        mpatches.Patch(color=(1.0, 0.6, 0.4), label="Face Skin"),
        mpatches.Patch(color=(0.6, 0.2, 0.8), label="Hair"),
        mpatches.Patch(color=(0.2, 0.3, 0.9), label="Clothes"),
        mpatches.Patch(color=(0.0, 1.0, 1.0), label="Eyes"),
        mpatches.Patch(color=(1.0, 0.0, 0.4), label="Lips"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=8, frameon=True, facecolor=CARD_BG, edgecolor=GRID_COL, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Qualitative Mask Comparison Across 4 Real Album Scenes — Binary Person Masks vs. Morph's 10-Region SegFormer Parsing",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.90, bottom=0.07, left=0.05, right=0.99, wspace=0.06, hspace=0.08)
    out = FIG_DIR / "fig3_mask_visual_grid.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def make_fig4_distance_matrices(results: dict, photos: list[dict]):
    show_ids = ["no_seg", "deeplabv3_r50", "mask2former_swin", "morph_segformer"]
    by_id = {a["id"]: a for a in results["architectures"]}

    # Scene boundary indices
    scenes = [p["scene"] for p in photos]
    bounds = [i for i in range(1, len(scenes)) if scenes[i] != scenes[i - 1]]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.7), dpi=220)
    vmax = 1.6
    im = None
    for ax, aid in zip(axes, show_ids):
        a = by_id[aid]
        D = _compute_visual_D(aid, photos)
        im = ax.imshow(D, cmap="magma_r", vmin=0.0, vmax=vmax, interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="#FFFFFF", linewidth=0.7, linestyle="--", alpha=0.65)
            ax.axvline(b - 0.5, color="#FFFFFF", linewidth=0.7, linestyle="--", alpha=0.65)
        cv = a["clustering_visual"]
        ax.set_title(
            f"{a['short']}\nVis ARI={cv['best_thr']['ari']:.3f} | Sep={cv['separation_ratio']:.2f}x | Sil={cv['gt_silhouette']:.2f}",
            fontsize=9.5,
            fontweight="bold",
            color="#4F46E5" if aid == "morph_segformer" else INK,
            pad=8,
        )
        ax.set_xlabel("Photo Index (Scenes 1 → 9)", fontsize=8.5)
        if aid == show_ids[0]:
            ax.set_ylabel("Photo Index (Scenes 1 → 9)", fontsize=8.5)
        else:
            ax.set_yticks([])

    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.04, right=0.915, wspace=0.10)
    cax = fig.add_axes([0.93, 0.14, 0.014, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Pure-Visual Pairwise Distance (lower = more similar)", fontsize=9)
    fig.suptitle(
        "Pure-Visual Pairwise Scene Distance Matrices (88×88, Ordered by Ground-Truth Scene) — Brighter Diagonal Blocks = Cleaner Scene Separation",
        fontsize=12.6,
        fontweight="bold",
        y=0.97,
    )
    out = FIG_DIR / "fig4_distance_matrices.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def make_fig5_decision_matrix(results: dict):
    archs = results["architectures"]
    fig, ax = plt.subplots(figsize=(16.0, 5.4), dpi=220)
    ax.axis("off")

    cols = [
        "Architecture",
        "Family",
        "Params",
        "CPU Lat.",
        "Default ARI",
        "Pure-Vis ARI",
        "BG Sil.",
        "Edge Align",
        "Regions",
        "Slide Verdict",
    ]
    verdicts = {
        "no_seg": "Subject/clothes bias scene clusters",
        "lraspp_mobilenet": "Fastest, but coarse masks & 2/10 regions",
        "deeplabv3_r50": "3.4x slower than SegFormer-B0; 2/10 regions",
        "maskrcnn_r50": "Slowest CNN; box proposals; 2/10 regions",
        "mask2former_swin": "Strong scene masks, heavy; lacks face/clothes",
        "segformer_b0": "Best single-model speed/accuracy Pareto point",
        "morph_segformer": "CHOSEN: Top clustering + all 10 edit regions",
    }

    rows = []
    for a in archs:
        rows.append(
            [
                a["short"],
                a["family"],
                f"{a['params_m']:.1f}M",
                f"{a['mean_latency_s']:.2f}s",
                f"{a['clustering_default']['best_thr']['ari']:.3f}",
                f"{a['clustering_visual']['best_thr']['ari']:.3f}",
                f"{a['clustering_bg_only']['gt_silhouette']:.3f}",
                f"{a['mean_edge_align']:.3f}",
                f"{a['regions_supported']}/10",
                verdicts[a["id"]],
            ]
        )

    col_widths = [0.11, 0.145, 0.06, 0.065, 0.075, 0.08, 0.065, 0.075, 0.065, 0.26]
    tbl = ax.table(cellText=rows, colLabels=cols, colWidths=col_widths, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 2.05)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#E4E4E7")
        if r == 0:
            cell.set_facecolor("#18181B")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            aid = archs[r - 1]["id"]
            if aid == "morph_segformer":
                cell.set_facecolor("#EEF2FF")
                cell.set_text_props(color="#312E81", fontweight="bold")
            elif aid == "segformer_b0":
                cell.set_facecolor("#F0FDFA")
                cell.set_text_props(color="#115E59", fontweight="bold" if c in (0, 3, 5, 9) else "normal")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#FAFAFA")
                cell.set_text_props(color=INK)
            if c in (0, 1, 9):
                cell.set_text_props(ha="left")

    fig.suptitle(
        "Architecture Decision Matrix — Why Morph Uses a SegFormer-Based Pre-Clustering Stack",
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    fig.subplots_adjust(top=0.86, bottom=0.04, left=0.02, right=0.98)
    out = FIG_DIR / "fig5_decision_matrix.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def embed_png(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def write_html_report(results: dict, figs: dict[str, Path]):
    by_id = {a["id"]: a for a in results["architectures"]}
    sf_b0 = by_id["segformer_b0"]
    morph = by_id["morph_segformer"]
    noseg = by_id["no_seg"]
    dlv3 = by_id["deeplabv3_r50"]
    mrcnn = by_id["maskrcnn_r50"]
    m2f = by_id["mask2former_swin"]

    table_rows = []
    for a in results["architectures"]:
        cls = "row-chosen" if a["id"] == "morph_segformer" else ("row-pareto" if a["id"] == "segformer_b0" else "")
        table_rows.append(
            f"<tr class='{cls}'>"
            f"<td><strong>{a['short']}</strong><br><span class='sub'>{a['family']}</span></td>"
            f"<td>{a['params_m']:.1f}M</td>"
            f"<td>{a['mean_latency_s']:.2f}s</td>"
            f"<td>{a['clustering_default']['best_thr']['ari']:.3f}</td>"
            f"<td>{a['clustering_visual']['best_thr']['ari']:.3f}</td>"
            f"<td>{a['clustering_bg_only']['oracle_k']['ari']:.3f}</td>"
            f"<td>{a['clustering_bg_only']['gt_silhouette']:.3f}</td>"
            f"<td>{a['mean_edge_align']:.3f}</td>"
            f"<td><strong>{a['regions_supported']}/10</strong></td>"
            f"</tr>"
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Morph Architecture Experiment — SegFormer vs. Alternatives Before Clustering</title>
<style>
  :root {{ --bg:#faf9f6; --card:#ffffff; --ink:#18181b; --muted:#52525b; --border:#e4e4e7; --accent:#4f46e5; --teal:#0d9488; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--ink); line-height:1.55; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:36px 24px 64px; }}
  header {{ border-bottom:1px solid var(--border); padding-bottom:20px; margin-bottom:28px; }}
  .eyebrow {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--accent); font-weight:600; }}
  h1 {{ margin:6px 0 8px; font-size:30px; letter-spacing:-.02em; }}
  .lead {{ color:var(--muted); max-width:860px; margin:0; font-size:15px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:24px 0 32px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px 18px; }}
  .kpi .v {{ font-size:26px; font-weight:700; color:var(--accent); letter-spacing:-.02em; }}
  .kpi .l {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  section {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:24px; margin-bottom:24px; }}
  h2 {{ margin:0 0 10px; font-size:19px; letter-spacing:-.01em; }}
  p {{ margin:0 0 14px; color:#27272a; font-size:14.5px; }}
  figure {{ margin:14px 0 0; }}
  figure img {{ width:100%; height:auto; border-radius:8px; border:1px solid var(--border); display:block; }}
  figcaption {{ font-size:12.5px; color:var(--muted); margin-top:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; margin-top:10px; }}
  th, td {{ padding:10px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#18181b; color:#fff; font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.04em; }}
  .sub {{ font-size:11.5px; color:var(--muted); font-weight:400; }}
  .row-chosen {{ background:#eef2ff; }}
  .row-pareto {{ background:#f0fdfa; }}
  .reasons {{ display:grid; grid-template-columns:repeat(2,1fr); gap:16px; margin-top:12px; }}
  .reason {{ border:1px solid var(--border); border-left:4px solid var(--accent); border-radius:8px; padding:14px 16px; background:#fcfcfd; }}
  .reason h3 {{ margin:0 0 6px; font-size:15px; }}
  .reason p {{ margin:0; font-size:13.5px; color:var(--muted); }}
  @media (max-width:860px) {{ .kpis,.reasons {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="eyebrow">Morph Architecture Experiment · Branch: experiment/segformer-vs-alternatives</div>
    <h1>Why SegFormer Before Scene Clustering?</h1>
    <p class="lead">Controlled benchmark of 7 pre-clustering segmentation architectures on Morph's 88-photo real-world album (9 ground-truth scenes), evaluating scene clustering accuracy (ARI / Silhouette), CPU latency, boundary precision, and downstream regional editing coverage.</p>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="v">{morph['clustering_visual']['best_thr']['ari']:.3f} vs {noseg['clustering_visual']['best_thr']['ari']:.3f}</div><div class="l">Pure-Visual Clustering ARI (Morph SegFormer vs. No Segmentation)</div></div>
    <div class="kpi"><div class="v">{sf_b0['mean_latency_s']:.2f}s / photo</div><div class="l">SegFormer-B0 CPU Latency ({dlv3['mean_latency_s']/sf_b0['mean_latency_s']:.1f}× faster than DeepLabV3, {mrcnn['mean_latency_s']/sf_b0['mean_latency_s']:.1f}× faster than Mask R-CNN)</div></div>
    <div class="kpi"><div class="v">10 / 10 Regions</div><div class="l">Downstream Editing Masks Reused from the Same Pre-Clustering Pass</div></div>
    <div class="kpi"><div class="v">{morph['mean_edge_align']:.3f}</div><div class="l">Boundary Edge Alignment (Guided SegFormer vs. {dlv3['mean_edge_align']:.3f} DeepLabV3)</div></div>
  </div>

  <section>
    <h2>1. Quantitative Benchmark Summary (88 Photos · 9 Ground-Truth Scenes)</h2>
    <table>
      <thead>
        <tr>
          <th>Architecture</th><th>Params</th><th>CPU Lat.</th><th>Default ARI</th><th>Pure-Vis ARI</th><th>BG-Only K=9 ARI</th><th>BG Silhouette</th><th>Edge Align</th><th>Regions</th>
        </tr>
      </thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>
    <figure><img src="{embed_png(figs['fig5'])}" alt="Decision Matrix"/></figure>
  </section>

  <section>
    <h2>2. Scene Clustering Accuracy &amp; Threshold Stability</h2>
    <p>Masking foreground people out of DINOv2 patch embeddings and Lab color statistics before Agglomerative Clustering prevents the subject's clothing and pose from dominating scene similarity. Pure-visual evaluation (removing EXIF timestamps) isolates the true contribution of each segmentation model.</p>
    <figure><img src="{embed_png(figs['fig1'])}" alt="Clustering Performance"/></figure>
  </section>

  <section>
    <h2>3. Speed–Accuracy Pareto Frontier &amp; Downstream Mask Reuse</h2>
    <p>On CPU-first local hardware, <strong>SegFormer-B0</strong> achieves the fastest high-accuracy transformer operating point ({sf_b0['mean_latency_s']:.2f}s/photo, 3.7M params), beating both DeepLabV3-ResNet50 ({dlv3['mean_latency_s']:.2f}s) and Mask R-CNN ({mrcnn['mean_latency_s']:.2f}s) while providing sky and vegetation masks too. Running <strong>Morph's SegFormer Trio</strong> once before clustering pays a single upfront cost that simultaneously powers clustering, face-aware reference selection, and all 10 regional editing sliders.</p>
    <figure><img src="{embed_png(figs['fig2'])}" alt="Pareto Frontier"/></figure>
  </section>

  <section>
    <h2>4. Visual Mask Comparison Across Real Album Scenes</h2>
    <p>Binary person segmenters (LRASPP, DeepLabV3, Mask R-CNN) only separate person vs. background; scene transformers (Mask2Former, SegFormer-B0) add sky and vegetation. Only Morph's unified SegFormer stack delivers fine-grained hair, facial skin, body skin, eyes, lips, clothing, sky, and vegetation with edge-aware guided filtering.</p>
    <figure><img src="{embed_png(figs['fig3'])}" alt="Visual Mask Grid"/></figure>
  </section>

  <section>
    <h2>5. Pure-Visual Scene Distance Matrix Structure</h2>
    <p>Ordering all 88 photos by their 9 ground-truth scenes reveals how cleanly each architecture separates same-scene pairs (dark diagonal blocks) from cross-scene pairs (bright off-diagonal regions).</p>
    <figure><img src="{embed_png(figs['fig4'])}" alt="Distance Matrices"/></figure>
  </section>

  <section>
    <h2>6. Why Morph Chose a SegFormer-Based Architecture (Slide Takeaways)</h2>
    <div class="reasons">
      <div class="reason">
        <h3>1. Background-Pure Scene Clustering</h3>
        <p>By masking people cleanly out of DINOv2 patch tokens and Lab color stats, SegFormer separates <em>where/how a photo was lit</em> from <em>who is in it</em> — improving pure-visual clustering and producing tighter within-scene blocks.</p>
      </div>
      <div class="reason">
        <h3>2. Zero-Waste Multi-Task Reuse (10/10 Regions)</h3>
        <p>SegFormer is the only architecture family with strong open checkpoints across all three domains Morph needs (ADE20K scene, human/clothing parsing, and face parsing). One cached pass before clustering powers clustering, face-aware reference ranking, and regional edit transfer.</p>
      </div>
      <div class="reason">
        <h3>3. Native Arbitrary-Aspect-Ratio Inference</h3>
        <p>SegFormer's hierarchical MiT encoder uses overlapping patch embeddings with <em>no fixed positional encodings</em>, seamlessly handling landscape (3:2), portrait (2:3), person crops, and face crops without distortion artifacts.</p>
      </div>
      <div class="reason">
        <h3>4. CPU-Friendly All-MLP Decoder &amp; Soft Masks</h3>
        <p>SegFormer-B0 (3.7M params, {sf_b0['mean_latency_s']:.2f}s/photo on CPU) is {dlv3['mean_latency_s']/sf_b0['mean_latency_s']:.1f}× faster than DeepLabV3 and {mrcnn['mean_latency_s']/sf_b0['mean_latency_s']:.1f}× faster than Mask R-CNN, while outputting calibrated soft probabilities ideal for guided-filter edge snapping and halo-free photo editing.</p>
      </div>
    </div>
  </section>
</div>
</body>
</html>
"""
    out = BASE_DIR / "report.html"
    out.write_text(html)
    return out


def main():
    results, photos = load_data()
    figs = {
        "fig1": make_fig1_clustering(results),
        "fig2": make_fig2_pareto(results),
        "fig3": make_fig3_visual_grid(photos),
        "fig4": make_fig4_distance_matrices(results, photos),
        "fig5": make_fig5_decision_matrix(results),
    }
    report = write_html_report(results, figs)
    print("Generated figures:")
    for k, p in figs.items():
        print(f"  {k}: {p}")
    print(f"Generated report: {report}")


if __name__ == "__main__":
    main()
