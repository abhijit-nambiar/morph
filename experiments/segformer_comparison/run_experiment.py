"""Benchmark pre-clustering segmentation architectures on Morph's 88-photo album.

Compares 7 configurations feeding into Morph's exact scene-clustering pipeline
(DINOv2 background-masked embeddings + background Lab statistics + AgglomerativeClustering):

  1. no_seg            - Raw unmasked DINOv2 + global Lab (ablation baseline)
  2. lraspp_mobilenet  - LRASPP-MobileNetV3-Large (lightweight CNN, 3.2M params)
  3. deeplabv3_r50     - DeepLabV3-ResNet50 (dilated atrous CNN, 42.0M params)
  4. maskrcnn_r50      - Mask R-CNN ResNet50-FPN v2 (two-stage instance CNN, 46.4M params)
  5. mask2former_swin  - Mask2Former Swin-Tiny ADE20K (masked-attention transformer, 47.4M params)
  6. segformer_b0      - SegFormer-B0 ADE20K (single MiT-B0 + All-MLP, 3.7M params)
  7. morph_segformer   - Morph SegFormer Trio (MiT-B2 clothes + MiT-B0 ADE + Face-Parsing + guided filter)

All intermediate embeddings, masks (for representative visual comparisons), timings, and
clustering metrics are cached to `experiments/segformer_comparison/artifacts/`.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)

from morph.album import Embedder, region_stats
from morph.colorspace import srgb_to_lab
from morph.imageio import load_rgb, read_info
from morph.segment import (
    FACE_MODEL,
    HUMAN_MODEL,
    SCENE_MODEL,
    Segmenter,
    _SKY,
    _VEGETATION,
    _group_probs,
    overlay,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIGINALS_DIR = REPO_ROOT / "Morph" / "originals"
GT_CSV = REPO_ROOT / "outputs" / "morph-reconstruction" / "scene-assignments.csv"
OUT_DIR = Path(__file__).resolve().parent / "artifacts"
WORK_CACHE = OUT_DIR / "work_1024"
ARCH_CACHE = OUT_DIR / "arch_cache"

THREADS = min(8, os.cpu_count() or 4)
torch.set_num_threads(THREADS)

# 4 diverse showcase photos spanning different scenes & compositions for visual mask grids
VISUAL_SAMPLES = [
    "DSC_0901-1.jpg",   # Scene 01: outdoor portrait / wide setting
    "DSC_0958-15.jpg",  # Scene 02: different setting / framing
    "DSC_1083-37.jpg",  # Scene 05: portrait / subject detail
    "DSC_1326-73.jpg",  # Scene 08: second shoot day / lighting
]

ARCH_SPECS = [
    {
        "id": "no_seg",
        "label": "No Segmentation\n(Global DINOv2)",
        "short": "No Seg",
        "family": "Ablation Baseline",
        "params_m": 0.0,
        "regions_supported": 0,
    },
    {
        "id": "lraspp_mobilenet",
        "label": "LRASPP\nMobileNetV3",
        "short": "LRASPP-MNv3",
        "family": "Lightweight CNN",
        "params_m": 3.2,
        "regions_supported": 2,
    },
    {
        "id": "deeplabv3_r50",
        "label": "DeepLabV3\nResNet-50",
        "short": "DeepLabV3-R50",
        "family": "Dilated Atrous CNN",
        "params_m": 42.0,
        "regions_supported": 2,
    },
    {
        "id": "maskrcnn_r50",
        "label": "Mask R-CNN\nR50-FPN v2",
        "short": "Mask R-CNN",
        "family": "Two-Stage Instance CNN",
        "params_m": 46.4,
        "regions_supported": 2,
    },
    {
        "id": "mask2former_swin",
        "label": "Mask2Former\nSwin-Tiny",
        "short": "Mask2Former",
        "family": "Masked-Attn Transformer",
        "params_m": 47.4,
        "regions_supported": 4,
    },
    {
        "id": "segformer_b0",
        "label": "SegFormer-B0\n(ADE20K)",
        "short": "SegFormer-B0",
        "family": "Hierarchical Transformer",
        "params_m": 3.7,
        "regions_supported": 4,
    },
    {
        "id": "morph_segformer",
        "label": "Morph SegFormer\n(3-Model Trio)",
        "short": "Morph SegFormer",
        "family": "Hierarchical Transformer",
        "params_m": 115.6,
        "regions_supported": 10,
    },
]


def load_ground_truth() -> list[dict]:
    rows = []
    with open(GT_CSV) as f:
        for r in csv.DictReader(f):
            name = Path(r["source"]).name
            p = ORIGINALS_DIR / name
            if p.exists():
                rows.append({"name": name, "path": str(p), "scene": r["scene"]})
    # Sort chronologically as Morph does
    WORK_CACHE.mkdir(parents=True, exist_ok=True)
    meta_path = WORK_CACHE / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if len(meta) == len(rows):
            return meta
    out = []
    for i, r in enumerate(rows):
        info = read_info(r["path"])
        work_file = WORK_CACHE / f"{Path(r['name']).stem}.png"
        if not work_file.exists():
            img = load_rgb(r["path"], max_side=1024)
            u8 = (img * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(str(work_file), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
            h, w = u8.shape[:2]
        else:
            im = cv2.imread(str(work_file), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
        out.append(
            {
                "name": r["name"],
                "scene": r["scene"],
                "captured": info.captured.isoformat() if info.captured else None,
                "work_path": str(work_file),
                "h": h,
                "w": w,
            }
        )
        if (i + 1) % 20 == 0 or i == len(rows) - 1:
            print(f"[prep] cached {i + 1}/{len(rows)} working images", flush=True)
    out.sort(key=lambda x: (x["captured"] or "", x["name"]))
    meta_path.write_text(json.dumps(out, indent=1))
    return out


def load_work_rgb(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    bgr = cv2.imread(rec["work_path"], cv2.IMREAD_COLOR)
    u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return u8.astype(np.float32) / 255.0, u8


def resize_max_side(u8: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = u8.shape[:2]
    if max(h, w) <= max_side:
        return u8
    s = max_side / max(h, w)
    return cv2.resize(u8, (max(32, round(w * s)), max(32, round(h * s))), interpolation=cv2.INTER_AREA)


def compute_lab_bg_vec(img: np.ndarray, bg_mask: np.ndarray) -> np.ndarray:
    lab = srgb_to_lab(img).reshape(-1, 3)
    w = bg_mask.reshape(-1).astype(np.float32)
    tot = float(w.sum())
    if tot < 50:
        w = np.ones(lab.shape[0], np.float32)
        tot = float(len(w))
    mu = (lab * w[:, None]).sum(0) / tot
    sd = np.sqrt(((lab - mu) ** 2 * w[:, None]).sum(0) / tot)
    return np.array([mu[0], mu[1], mu[2], sd[0]], dtype=np.float32)


def boundary_edge_alignment(u8: np.ndarray, person_mask: np.ndarray) -> float:
    """Measure how well predicted mask boundaries align with true image edges (higher = sharper alignment)."""
    gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    img_grad = np.hypot(gx, gy)
    img_grad = img_grad / (np.percentile(img_grad, 95) + 1e-6)
    img_grad = np.clip(img_grad, 0, 1)

    mx = cv2.Sobel(person_mask.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    my = cv2.Sobel(person_mask.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    m_grad = np.hypot(mx, my)
    tot = float(m_grad.sum())
    if tot < 1e-3:
        return 0.0
    return float((m_grad * img_grad).sum() / tot)


def run_architecture(arch_id: str, photos: list[dict], embedder: Embedder) -> dict:
    ARCH_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = ARCH_CACHE / f"{arch_id}.npz"
    meta_file = ARCH_CACHE / f"{arch_id}.json"
    if cache_file.exists() and meta_file.exists():
        print(f"[{arch_id}] loaded from cache", flush=True)
        return json.loads(meta_file.read_text())

    print(f"[{arch_id}] running on {len(photos)} photos...", flush=True)
    sample_dir = OUT_DIR / "sample_masks" / arch_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Load model once
    model = None
    proc = None
    transforms = None
    person_idx = None
    seg = None
    actual_params_m = 0.0

    if arch_id == "lraspp_mobilenet":
        import torchvision.models.segmentation as tv_seg

        w = tv_seg.LRASPP_MobileNet_V3_Large_Weights.DEFAULT
        model = tv_seg.lraspp_mobilenet_v3_large(weights=w).eval()
        transforms = w.transforms()
        person_idx = w.meta["categories"].index("person")
        actual_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    elif arch_id == "deeplabv3_r50":
        import torchvision.models.segmentation as tv_seg

        w = tv_seg.DeepLabV3_ResNet50_Weights.DEFAULT
        model = tv_seg.deeplabv3_resnet50(weights=w).eval()
        transforms = w.transforms()
        person_idx = w.meta["categories"].index("person")
        actual_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    elif arch_id == "maskrcnn_r50":
        import torchvision.models.detection as tv_det

        w = tv_det.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = tv_det.maskrcnn_resnet50_fpn_v2(weights=w).eval()
        transforms = w.transforms()
        person_idx = w.meta["categories"].index("person")
        actual_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    elif arch_id == "mask2former_swin":
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        mid = "facebook/mask2former-swin-tiny-ade-semantic"
        proc = AutoImageProcessor.from_pretrained(mid)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(mid).eval()
        person_idx = next(int(k) for k, v in model.config.id2label.items() if str(v).lower() == "person")
        actual_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    elif arch_id == "segformer_b0":
        seg = Segmenter(threads=THREADS)
        _, m = seg._load(SCENE_MODEL)
        actual_params_m = sum(p.numel() for p in m.parameters()) / 1e6
    elif arch_id == "morph_segformer":
        seg = Segmenter(threads=THREADS)
        tot_p = 0
        for mid in (HUMAN_MODEL, SCENE_MODEL, FACE_MODEL):
            _, m = seg._load(mid)
            tot_p += sum(p.numel() for p in m.parameters())
        actual_params_m = tot_p / 1e6

    emb_glob_list = []
    emb_bg_list = []
    lab_bg_list = []
    latencies = []
    person_covs = []
    edge_aligns = []
    # Also store downsampled 128x128 person masks for cross-model IoU analysis
    person_masks_128 = []

    for i, rec in enumerate(photos):
        img, u8 = load_work_rgb(rec)
        h, w = u8.shape[:2]

        t0 = time.perf_counter()
        extra_overlay = None

        if arch_id == "no_seg":
            person = np.zeros((h, w), dtype=np.float32)
            bg = np.ones((h, w), dtype=np.float32)
        elif arch_id in ("lraspp_mobilenet", "deeplabv3_r50"):
            x640 = resize_max_side(u8, 640)
            pil = Image.fromarray(x640)
            inp = transforms(pil).unsqueeze(0)
            with torch.no_grad():
                logits = model(inp)["out"]
                logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                person = logits.softmax(1)[0, person_idx].cpu().numpy().astype(np.float32)
            bg = np.clip(1.0 - person, 0.0, 1.0)
        elif arch_id == "maskrcnn_r50":
            x640 = resize_max_side(u8, 640)
            pil = Image.fromarray(x640)
            inp = transforms(pil)
            with torch.no_grad():
                pred = model([inp])[0]
            person_small = np.zeros(x640.shape[:2], dtype=np.float32)
            labels_np = pred["labels"].cpu().numpy()
            scores_np = pred["scores"].cpu().numpy()
            masks_np = pred["masks"].cpu().numpy()  # (N, 1, H, W)
            for lbl, sc, mk in zip(labels_np, scores_np, masks_np):
                if lbl == person_idx and sc >= 0.5:
                    person_small = np.maximum(person_small, mk[0] * float(sc))
            person = cv2.resize(person_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            person = np.clip(person, 0.0, 1.0)
            bg = np.clip(1.0 - person, 0.0, 1.0)
        elif arch_id == "mask2former_swin":
            x640 = resize_max_side(u8, 640)
            pil = Image.fromarray(x640)
            inputs = proc(images=pil, return_tensors="pt")
            with torch.no_grad():
                out = model(**inputs)
                class_probs = out.class_queries_logits.softmax(-1)[..., :-1]  # (1, Q, C)
                mask_probs = out.masks_queries_logits.sigmoid()  # (1, Q, Hm, Wm)
                sem = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)
                sem = torch.nn.functional.interpolate(sem, size=(h, w), mode="bilinear", align_corners=False)[0]
                sem_sum = sem.sum(0, keepdim=True).clamp(min=1e-6)
                sem_norm = sem / sem_sum
                person = sem_norm[person_idx].cpu().numpy().astype(np.float32)
                if rec["name"] in VISUAL_SAMPLES:
                    sem_np = sem_norm.cpu().numpy()
                    sc_groups = _group_probs(sem_np, model.config.id2label, {"sky": _SKY, "vegetation": _VEGETATION})
                    extra_overlay = {"person": person, "sky": sc_groups["sky"], "vegetation": sc_groups["vegetation"]}
            person = np.clip(person, 0.0, 1.0)
            bg = np.clip(1.0 - person, 0.0, 1.0)
        elif arch_id == "segformer_b0":
            sprobs, slabels = seg._probs(SCENE_MODEL, u8, resize_to=640)
            p_ids = [int(k) for k, v in slabels.items() if str(v).lower() == "person"]
            person = np.clip(sprobs[p_ids].sum(0), 0.0, 1.0).astype(np.float32)
            bg = np.clip(1.0 - person, 0.0, 1.0)
            if rec["name"] in VISUAL_SAMPLES:
                sc_groups = _group_probs(sprobs, slabels, {"sky": _SKY, "vegetation": _VEGETATION})
                extra_overlay = {"person": person, "sky": sc_groups["sky"], "vegetation": sc_groups["vegetation"]}
        elif arch_id == "morph_segformer":
            rm = seg.segment(u8)
            person = rm.masks["subject"]
            bg = rm.masks["background"]
            if rec["name"] in VISUAL_SAMPLES:
                ov = overlay(img, rm)
                ov_u8 = (np.clip(ov, 0, 1) * 255 + 0.5).astype(np.uint8)
                cv2.imwrite(str(sample_dir / f"{Path(rec['name']).stem}_regions.png"), cv2.cvtColor(ov_u8, cv2.COLOR_RGB2BGR))
                extra_overlay = {"person": person, "sky": rm.masks["sky"], "vegetation": rm.masks["vegetation"]}

        dt = time.perf_counter() - t0
        latencies.append(dt)
        person_covs.append(float(person.mean()))
        edge_aligns.append(boundary_edge_alignment(u8, person))
        person_masks_128.append(cv2.resize(person, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float16))

        # Save visual sample masks
        if rec["name"] in VISUAL_SAMPLES:
            stem = Path(rec["name"]).stem
            np.save(sample_dir / f"{stem}_person.npy", person.astype(np.float16))
            if extra_overlay is not None:
                np.savez_compressed(
                    sample_dir / f"{stem}_extra.npz",
                    **{k: v.astype(np.float16) for k, v in extra_overlay.items()},
                )

        # Feed into Morph's exact DINOv2 embedder + Lab background stats
        g_emb, b_emb = embedder(img, None if arch_id == "no_seg" else bg)
        emb_glob_list.append(g_emb)
        emb_bg_list.append(b_emb)
        lab_bg_list.append(compute_lab_bg_vec(img, bg))

        if (i + 1) % 20 == 0 or i == len(photos) - 1:
            print(f"  [{arch_id}] {i + 1}/{len(photos)} | avg_seg={np.mean(latencies):.2f}s/img", flush=True)

    np.savez_compressed(
        cache_file,
        emb_global=np.stack(emb_glob_list),
        emb_background=np.stack(emb_bg_list),
        lab_bg=np.stack(lab_bg_list),
        person_masks_128=np.stack(person_masks_128),
        latencies=np.array(latencies, dtype=np.float32),
        person_covs=np.array(person_covs, dtype=np.float32),
        edge_aligns=np.array(edge_aligns, dtype=np.float32),
    )

    summary = {
        "id": arch_id,
        "params_m": round(actual_params_m, 2),
        "mean_latency_s": round(float(np.mean(latencies)), 4),
        "median_latency_s": round(float(np.median(latencies)), 4),
        "p95_latency_s": round(float(np.percentile(latencies, 95)), 4),
        "total_time_s": round(float(np.sum(latencies)), 2),
        "mean_person_cov": round(float(np.mean(person_covs)), 4),
        "mean_edge_align": round(float(np.mean(edge_aligns)), 4),
    }
    meta_file.write_text(json.dumps(summary, indent=2))

    del model, proc, seg
    gc.collect()
    return summary


def compute_distance_matrix(
    emb_bg: np.ndarray,
    emb_glob: np.ndarray,
    lab_bg: np.ndarray,
    timestamps: list[float | None],
    w_bg: float = 0.55,
    w_glob: float = 0.20,
    w_color: float = 0.15,
    w_time: float = 0.10,
) -> np.ndarray:
    """Exact replica of morph.scenes.distance_matrix."""
    d_bg = np.clip(1.0 - emb_bg @ emb_bg.T, 0.0, 2.0)
    d_gl = np.clip(1.0 - emb_glob @ emb_glob.T, 0.0, 2.0)
    cols = lab_bg / np.array([25.0, 12.0, 12.0, 15.0], np.float32)
    d_col = np.sqrt(((cols[:, None] - cols[None]) ** 2).sum(-1)) / 4.0
    n = len(timestamps)
    d_t = np.zeros((n, n), np.float32)
    if all(t is not None for t in timestamps):
        t = np.array(timestamps)
        d_t = np.clip(np.abs(t[:, None] - t[None]) / 1800.0, 0.0, 1.0)
    for D in (d_bg, d_gl, d_col):
        med = np.median(D[np.triu_indices(n, 1)]) if n > 1 else 1.0
        D /= max(float(med), 1e-6)
    D = (w_bg * d_bg + w_glob * d_gl + w_color * d_col + w_time * d_t * 2.0).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    return D


def evaluate_clustering(D: np.ndarray, gt_labels: list[str], default_thr: float = 0.40) -> dict:
    gt_unique = sorted(set(gt_labels))
    y_true = np.array([gt_unique.index(s) for s in gt_labels])
    n_gt = len(gt_unique)

    # Distance separability: intra-scene vs inter-scene ratio + ground-truth silhouette
    same = y_true[:, None] == y_true[None, :]
    triu = np.triu(np.ones_like(same, dtype=bool), k=1)
    intra_mean = float(D[same & triu].mean())
    inter_mean = float(D[(~same) & triu].mean())
    sep_ratio = inter_mean / max(intra_mean, 1e-6)
    gt_sil = float(silhouette_score(D, y_true, metric="precomputed"))

    # Sweep thresholds
    thresholds = [round(t, 3) for t in np.linspace(0.20, 0.70, 51)]
    sweep = []
    for thr in thresholds:
        pred = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=thr
        ).fit_predict(D)
        sweep.append(
            {
                "threshold": thr,
                "n_clusters": int(len(set(pred))),
                "ari": float(adjusted_rand_score(y_true, pred)),
                "nmi": float(normalized_mutual_info_score(y_true, pred)),
                "v_measure": float(v_measure_score(y_true, pred)),
                "homogeneity": float(homogeneity_score(y_true, pred)),
                "completeness": float(completeness_score(y_true, pred)),
            }
        )

    # Fixed oracle K = n_gt clusters (eliminates threshold sensitivity completely)
    pred_k = AgglomerativeClustering(
        n_clusters=n_gt, metric="precomputed", linkage="average"
    ).fit_predict(D)
    oracle_k = {
        "n_clusters": n_gt,
        "ari": round(float(adjusted_rand_score(y_true, pred_k)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_true, pred_k)), 4),
        "v_measure": round(float(v_measure_score(y_true, pred_k)), 4),
    }

    default_row = min(sweep, key=lambda r: abs(r["threshold"] - default_thr))
    best_row = max(sweep, key=lambda r: r["ari"])

    return {
        "intra_mean": round(intra_mean, 4),
        "inter_mean": round(inter_mean, 4),
        "separation_ratio": round(sep_ratio, 4),
        "gt_silhouette": round(gt_sil, 4),
        "default_thr": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in default_row.items()},
        "best_thr": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best_row.items()},
        "oracle_k": oracle_k,
        "sweep": sweep,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    photos = load_ground_truth()
    print(f"Loaded {len(photos)} photos across {len(set(p['scene'] for p in photos))} ground-truth scenes.", flush=True)

    embedder = Embedder(threads=THREADS)
    embedder._load()

    arch_summaries = {}
    for spec in ARCH_SPECS:
        arch_summaries[spec["id"]] = run_architecture(spec["id"], photos, embedder)

    # Load all cached embeddings & evaluate clustering modes
    gt_labels = [p["scene"] for p in photos]
    timestamps = [datetime.fromisoformat(p["captured"]).timestamp() if p["captured"] else None for p in photos]

    # Reference person masks from Morph SegFormer for mask IoU comparison
    ref_masks = np.load(ARCH_CACHE / "morph_segformer.npz")["person_masks_128"].astype(np.float32) > 0.5

    results = {"n_photos": len(photos), "n_scenes": len(set(gt_labels)), "architectures": []}

    for spec in ARCH_SPECS:
        aid = spec["id"]
        data = np.load(ARCH_CACHE / f"{aid}.npz")
        eb = data["emb_background"]
        eg = data["emb_global"]
        lab = data["lab_bg"]
        pm = data["person_masks_128"].astype(np.float32) > 0.5

        # IoU vs Morph SegFormer high-res reference mask
        if aid == "no_seg":
            mean_iou = 0.0
        else:
            inter = np.logical_and(pm, ref_masks).sum(axis=(1, 2))
            union = np.logical_or(pm, ref_masks).sum(axis=(1, 2))
            valid = union > 10
            mean_iou = float((inter[valid] / union[valid]).mean()) if valid.any() else 1.0

        # Mode A: Morph default weights (bg=0.55, glob=0.20, color=0.15, time=0.10)
        D_default = compute_distance_matrix(eb, eg, lab, timestamps, w_bg=0.55, w_glob=0.20, w_color=0.15, w_time=0.10)
        eval_default = evaluate_clustering(D_default, gt_labels, default_thr=0.40)

        # Mode B: Pure Visual (no EXIF timestamps: bg=0.65, glob=0.15, color=0.20, time=0.0)
        D_visual = compute_distance_matrix(eb, eg, lab, timestamps, w_bg=0.65, w_glob=0.15, w_color=0.20, w_time=0.0)
        eval_visual = evaluate_clustering(D_visual, gt_labels, default_thr=0.45)

        # Mode C: Background-Only Embedding (purest test of segmentation mask quality: bg=1.0)
        D_bg_only = compute_distance_matrix(eb, eg, lab, timestamps, w_bg=1.0, w_glob=0.0, w_color=0.0, w_time=0.0)
        eval_bg_only = evaluate_clustering(D_bg_only, gt_labels, default_thr=0.45)

        entry = {
            **spec,
            **arch_summaries[aid],
            "mask_iou_vs_morph": round(mean_iou, 4),
            "clustering_default": eval_default,
            "clustering_visual": eval_visual,
            "clustering_bg_only": eval_bg_only,
        }
        results["architectures"].append(entry)

    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {out_json}", flush=True)

    # Print crisp summary table
    print("\n=== EXPERIMENT SUMMARY ===")
    hdr = f"{'Architecture':<18} {'Params':>7} {'Lat(s)':>7} {'Reg':>4} {'EdgeAl':>7} {'Def ARI':>8} {'Vis ARI':>8} {'BG-K ARI':>9} {'BG Sil':>7}"
    print(hdr)
    print("-" * len(hdr))
    for a in results["architectures"]:
        print(
            f"{a['short']:<18} {a['params_m']:>6.1f}M {a['mean_latency_s']:>6.2f}s {a['regions_supported']:>2}/10 "
            f"{a['mean_edge_align']:>7.3f} "
            f"{a['clustering_default']['best_thr']['ari']:>8.3f} "
            f"{a['clustering_visual']['best_thr']['ari']:>8.3f} "
            f"{a['clustering_bg_only']['oracle_k']['ari']:>9.3f} "
            f"{a['clustering_bg_only']['gt_silhouette']:>7.3f}"
        )


if __name__ == "__main__":
    main()
