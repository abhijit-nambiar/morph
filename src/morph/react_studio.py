"""Local HTTP API for the React Album Studio.

Runs on loopback (127.0.0.1) and keeps each album in its own project directory
while reusing the existing Morph engine (Album, Project, scenes, propagate,
export, imageio). All authored error and status messages are lowercase; user
filenames and user-supplied values keep their original case.
"""

from __future__ import annotations

import argparse
import io
import ipaddress
import json
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import cv2
import numpy as np
from PIL import Image

from . import album as album_mod
from .album import Album
from .export import add_grain, output_names, render_photo, verify
from .imageio import IMAGE_SUFFIXES, is_raw, load_preview, load_rgb_bytes, read_info, save_image
from .project import Project
from .preset import recipe_to_cube, recipe_to_xmp, scene_recipe, xmp_omissions
from .propagate import make_reference, propagate
from .recipe import Recipe
from .render import render_recipe
from .scenes import cluster
from .segment import FACE_MODEL, HUMAN_MODEL, SCENE_MODEL, Segmenter

PREVIEW_SIDE = 1400
THUMB_SIDE = 360


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jpeg_bytes(img: np.ndarray, max_side: int | None = PREVIEW_SIDE, quality: int = 88) -> bytes:
    if max_side and max(img.shape[:2]) > max_side:
        scale = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _safe_filename(raw: str) -> str:
    # Strip any directory segments (Unix or Windows) without altering case.
    name = raw.replace("\\", "/").split("/")[-1].strip()
    if not name or name in (".", ".."):
        return "photo.jpg"
    return name


def _lowercase_message(text: str) -> str:
    text = text.strip()
    if not text:
        return "unexpected error"
    return text[0].lower() + text[1:]


def _disambiguate_name(
    existing_lower: set[str],
    filename: str,
    existing_stems: set[str] | None = None,
    existing_files: list[Path] | None = None,
) -> str:
    path = Path(filename)
    stem, suffix = path.stem, path.suffix
    same_name = filename.lower() in existing_lower
    same_stem_files = [p for p in existing_files or [] if p.stem.lower() == stem.lower()]
    if not same_name and same_stem_files and all(is_raw(p) != is_raw(path) for p in same_stem_files):
        return filename
    if not same_name and (existing_stems is None or stem.lower() not in existing_stems):
        return filename
    idx = 2 if same_name else 1
    while f"{stem}-{idx}{suffix}".lower() in existing_lower or (
        existing_stems is not None and f"{stem}-{idx}".lower() in existing_stems
    ):
        idx += 1
    return f"{stem}-{idx}{suffix}"


def _default_export_meta() -> dict:
    return {
        "status": "none",
        "exported_count": 0,
        "total_count": 0,
        "failed": [],
        "files": {},
        "zip_ready": False,
        "zip_bytes": 0,
        "error": None,
        "updated_at": None,
    }


class _ModelPool:
    """Process-wide lazily loaded analysis models to avoid repeated loads across albums."""

    def __init__(self):
        self._lock = threading.Lock()
        self.segmenter: Segmenter | None = None
        self.embedder: Embedder | None = None

    @property
    def ready(self) -> bool:
        if self.segmenter is None or self.embedder is None:
            return False
        seg_ok = (not isinstance(self.segmenter, Segmenter)) or all(
            m in getattr(self.segmenter, "_models", {}) for m in (HUMAN_MODEL, SCENE_MODEL, FACE_MODEL)
        )
        emb_ok = (not hasattr(self.embedder, "_load")) or (getattr(self.embedder, "_model", None) is not None)
        return seg_ok and emb_ok

    def ensure_loaded(self, on_stage=None):
        with self._lock:
            if self.segmenter is None:
                self.segmenter = album_mod.Segmenter()
            if self.embedder is None:
                self.embedder = album_mod.Embedder()
            if isinstance(self.segmenter, Segmenter):
                models_dict = getattr(self.segmenter, "_models", {})
                for label, model_id in (
                    ("loading human segmentation model (first run may download weights)", HUMAN_MODEL),
                    ("loading scene parsing model (first run may download weights)", SCENE_MODEL),
                    ("loading face parsing model (first run may download weights)", FACE_MODEL),
                ):
                    if model_id not in models_dict:
                        if on_stage:
                            on_stage(label)
                        self.segmenter._load(model_id)
            if hasattr(self.embedder, "_load") and getattr(self.embedder, "_model", None) is None:
                if on_stage:
                    on_stage("loading scene embedding model (first run may download weights)")
                self.embedder._load()
            return self.segmenter, self.embedder


class ProjectSession:
    """Manages one album's project directory, metadata, previews, and background job."""

    def __init__(self, root: Path, models: _ModelPool, global_job_lock: threading.Lock):
        self.root = root.resolve()
        self.models = models
        self.global_job_lock = global_job_lock
        self.lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._project: Project | None = None
        self._suggestions = None
        self._preview_cache: dict[tuple[str, str], bytes] = {}
        self._upload_results: dict[str, dict] = {}

        self.root.mkdir(parents=True, exist_ok=True)
        self.originals_dir.mkdir(exist_ok=True)
        self.thumbs_dir.mkdir(exist_ok=True)

        self.meta = self._load_meta()
        self.job = self._load_job()
        if (self.root / "project.json").exists():
            try:
                self._project = Project(self.root)
            except Exception:  # noqa: BLE001
                self._project = None

    @property
    def originals_dir(self) -> Path:
        return self.root / "originals"

    @property
    def thumbs_dir(self) -> Path:
        return self.root / "thumbs"

    @property
    def export_dir(self) -> Path:
        return self.root / "export"

    @property
    def zip_path(self) -> Path:
        return self.export_dir / "album.zip"

    @property
    def meta_path(self) -> Path:
        return self.root / "studio_meta.json"

    @property
    def job_path(self) -> Path:
        return self.root / "job.json"

    def _load_meta(self) -> dict:
        if self.meta_path.exists():
            data = json.loads(self.meta_path.read_text())
            data.setdefault("imported", [])
            data.setdefault("unreadable", [])
            data.setdefault("skipped_scenes", [])
            data.setdefault("confirmed_references", [])
            data.setdefault("export", _default_export_meta())
            return data
        data = {
            "id": self.root.name,
            "created_at": _now_iso(),
            "imported": [],
            "unreadable": [],
            "skipped_scenes": [],
            "confirmed_references": [],
            "export": _default_export_meta(),
        }
        self._save_meta(data)
        return data

    def _save_meta(self, data: dict | None = None) -> None:
        if data is not None:
            self.meta = data
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, indent=1))
        tmp.replace(self.meta_path)

    def _load_job(self) -> dict:
        job = None
        if self.job_path.exists():
            try:
                job = json.loads(self.job_path.read_text())
                if job.get("state") == "running":
                    # Process restarted while a job was running; mark recoverable error.
                    job = {
                        **job,
                        "state": "error",
                        "indeterminate": False,
                        "error": "previous job was interrupted; please run this step again",
                    }
                    self._save_job(job)
            except Exception:  # noqa: BLE001
                pass
        export = self.meta.get("export", _default_export_meta())
        if export.get("zip_ready") and not self.zip_path.is_file():
            self.meta["export"] = {
                **_default_export_meta(),
                "status": "failed",
                "error": "previous export was interrupted; please run this step again",
                "updated_at": _now_iso(),
            }
            self._save_meta()
        if job is not None:
            return job
        return {"state": "idle", "kind": None, "stage": None, "stage_label": "", "i": 0, "n": 0, "indeterminate": False}

    def _save_job(self, job: dict) -> None:
        self.job = job
        tmp = self.job_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, indent=1))
        tmp.replace(self.job_path)

    def _set_job(self, **updates) -> dict:
        job = {**self.job, **updates, "updated_at": _now_iso()}
        self._save_job(job)
        return job

    def reload_project(self) -> None:
        self._project = Project(self.root) if (self.root / "project.json").exists() else None
        self._suggestions = None
        self._preview_cache.clear()

    def _ensure_project(self) -> Project:
        if self._project is None and (self.root / "project.json").exists():
            self._project = Project(self.root)
        if self._project is None:
            raise RuntimeError("album has not been analyzed yet")
        return self._project

    # ---- import -------------------------------------------------------------------------------
    def _ensure_import_allowed_locked(self) -> None:
        if (
            self.job.get("kind") == "analyze" and self.job.get("state") in {"running", "done"}
        ) or self._project is not None or (self.root / "project.json").exists():
            raise RuntimeError("this album is already grouped. start a new album to add more photos.")
        if self.job.get("state") == "running":
            raise RuntimeError("wait for the current job to finish before importing more photos")

    def import_photo(self, raw_filename: str, data: bytes, upload_id: str | None = None) -> dict:
        clean_name = _safe_filename(raw_filename)
        suffix = Path(clean_name).suffix.lower()

        with self.lock:
            if upload_id and upload_id in self._upload_results:
                return self._upload_results[upload_id]
            self._ensure_import_allowed_locked()
            if suffix not in IMAGE_SUFFIXES:
                res = self._record_unreadable(clean_name, f"unsupported file format ({suffix or 'no extension'})")
                if upload_id:
                    self._upload_results[upload_id] = res
                return res
            if not data:
                res = self._record_unreadable(clean_name, "file is empty")
                if upload_id:
                    self._upload_results[upload_id] = res
                return res

        tmp_dir = self.root / ".tmp_upload"
        tmp_dir.mkdir(exist_ok=True)
        tmp_file = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
        try:
            tmp_file.write_bytes(data)
            info = read_info(tmp_file)
            preview = load_preview(tmp_file, THUMB_SIDE)
            thumb_bytes = _jpeg_bytes(preview, THUMB_SIDE, quality=82)
        except Exception:  # noqa: BLE001
            tmp_file.unlink(missing_ok=True)
            with self.lock:
                if upload_id and upload_id in self._upload_results:
                    return self._upload_results[upload_id]
                self._ensure_import_allowed_locked()
                res = self._record_unreadable(clean_name, "could not decode image file")
                if upload_id:
                    self._upload_results[upload_id] = res
                return res

        with self.lock:
            if upload_id and upload_id in self._upload_results:
                tmp_file.unlink(missing_ok=True)
                return self._upload_results[upload_id]
            try:
                self._ensure_import_allowed_locked()
            except Exception:
                tmp_file.unlink(missing_ok=True)
                raise

            all_files = [p for p in self.originals_dir.iterdir() if p.is_file()]
            existing_lower = {p.name.lower() for p in all_files}
            existing_stems = {p.stem.lower() for p in all_files}
            original_names = {
                item["name"] for item in self.meta["imported"] if item["name"] == item["original_name"]
            }
            existing_files = [p for p in all_files if p.name in original_names]
            stored_name = _disambiguate_name(existing_lower, clean_name, existing_stems, existing_files)
            dest = self.originals_dir / stored_name
            tmp_file.replace(dest)

            thumb_path = self.thumbs_dir / f"{stored_name}.jpg"
            thumb_path.write_bytes(thumb_bytes)

            entry = {
                "name": stored_name,
                "original_name": clean_name,
                "width": int(info.width),
                "height": int(info.height),
                "size_bytes": len(data),
                "sha256": info.sha256,
            }
            self.meta["imported"].append(entry)
            self._save_meta()
            res = {"ok": True, "photo": entry}
            if upload_id:
                self._upload_results[upload_id] = res
            return res

    def _record_unreadable(self, filename: str, reason: str) -> dict:
        item = {"filename": filename, "reason": reason}
        self.meta["unreadable"].append(item)
        self._save_meta()
        return {"ok": False, "filename": filename, "error": reason}

    # ---- analysis & grouping ------------------------------------------------------------------
    def start_analysis(self) -> dict:
        with self._job_lock:
            if self.job.get("state") == "running":
                raise RuntimeError("another job is already running")
            if not self.meta["imported"]:
                raise ValueError("import at least one readable photo before grouping")
            total = len(self.meta["imported"])
            self._save_job(
                {
                    "state": "running",
                    "kind": "analyze",
                    "stage": "starting",
                    "stage_label": "starting album analysis",
                    "i": 0,
                    "n": total,
                    "photo": "",
                    "indeterminate": True,
                    "error": None,
                    "updated_at": _now_iso(),
                }
            )

        threading.Thread(target=self._run_analysis, args=(total,), daemon=True).start()
        return self.job

    def _run_analysis(self, total: int) -> None:
        with self.global_job_lock:
            try:
                def on_model_stage(label: str):
                    self._set_job(stage="loading_models", stage_label=label, indeterminate=True, i=0, n=total, photo="")

                if not self.models.ready:
                    on_model_stage("loading analysis models (first run may download weights)")
                segmenter, embedder = self.models.ensure_loaded(on_stage=on_model_stage)

                self._set_job(stage="analyzing", stage_label="analyzing photos", indeterminate=False, i=0, n=total, photo="")

                def progress(i: int, n: int, name: str = ""):
                    self._set_job(
                        stage="analyzing",
                        stage_label="analyzing photos",
                        indeterminate=False,
                        i=i,
                        n=n,
                        photo=Path(str(name)).name,
                    )

                cache_dir = self.root / "cache"
                album = Album(self.originals_dir, cache_dir).analyze(segmenter=segmenter, embedder=embedder, progress=progress)

                self._set_job(stage="grouping", stage_label="grouping album into scenes", indeterminate=True, photo="")
                scenes = cluster(album, threshold=0.4)
                project_meta = {
                    "album": str(self.originals_dir.resolve()),
                    "cache": str(album.cache.resolve()),
                    "scenes": [s.to_json() for s in scenes],
                }
                (self.root / "project.json").write_text(json.dumps(project_meta, indent=1))

                with self.lock:
                    if album.skipped:
                        existing = {(u["filename"], u["reason"]) for u in self.meta["unreadable"]}
                        for name, reason in album.skipped:
                            low_reason = _lowercase_message(reason)
                            if (name, low_reason) not in existing:
                                self.meta["unreadable"].append({"filename": name, "reason": low_reason})
                        self._save_meta()
                    self.reload_project()

                self._set_job(
                    state="done",
                    stage="done",
                    stage_label="scenes ready",
                    indeterminate=False,
                    i=len(album.photos),
                    n=len(album.photos),
                    photo="",
                )
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(traceback.format_exc())
                self._set_job(state="error", indeterminate=False, error="could not analyze album")

    # ---- references & scene skipping ----------------------------------------------------------
    def upload_reference(self, photo_name: str, edit_filename: str, data: bytes) -> dict:
        if not data:
            raise ValueError("uploaded edit file is empty")
        clean_edit = _safe_filename(edit_filename)
        try:
            target = load_rgb_bytes(data, clean_edit)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(traceback.format_exc())
            raise ValueError(f"could not decode {clean_edit}: unsupported or corrupt image file") from e

        with self.lock:
            project = self._ensure_project()
            if self.models.segmenter is not None and getattr(project, "_segmenter", None) is None:
                project._segmenter = self.models.segmenter
            if photo_name not in project.album.names:
                raise KeyError(f"photo not found in album: {photo_name}")
            try:
                ref = project.reference_from_target(photo_name, target, f"hand-edit:{clean_edit}")
            except ValueError as e:
                raise ValueError(_lowercase_message(str(e))) from e
            # New or replaced upload requires explicit confirmation in the UI.
            confirmed = set(self.meta.get("confirmed_references", []))
            confirmed.discard(ref.name)
            self.meta["confirmed_references"] = sorted(confirmed)
            self._save_meta()
            self._preview_cache.pop(("ref-target", ref.name), None)
            self._preview_cache.pop(("ref-fitted", ref.name), None)
            return {
                "ok": True,
                "photo": ref.name,
                "edit_filename": clean_edit,
                "confirmed": False,
                "guard": ref.guard,
                "fit": ref.fit,
            }

    def confirm_reference(self, photo_name: str) -> dict:
        with self.lock:
            project = self._ensure_project()
            ref = project.reference(photo_name)
            if ref is None:
                raise KeyError(f"no uploaded reference found for {photo_name}")
            confirmed = set(self.meta.get("confirmed_references", []))
            confirmed.add(ref.name)
            self.meta["confirmed_references"] = sorted(confirmed)
            scene_id = project.scene_of(ref.name)
            if scene_id in self.meta.get("skipped_scenes", []):
                self.meta["skipped_scenes"] = [s for s in self.meta["skipped_scenes"] if s != scene_id]
            self._save_meta()
            return {"ok": True, "photo": ref.name, "confirmed": True}

    def remove_reference(self, photo_name: str) -> dict:
        with self.lock:
            project = self._ensure_project()
            if photo_name not in project.album.names:
                raise KeyError(f"photo not found in album: {photo_name}")
            project.remove_reference(photo_name)
            confirmed = set(self.meta.get("confirmed_references", []))
            confirmed.discard(photo_name)
            self.meta["confirmed_references"] = sorted(confirmed)
            self._save_meta()
            self._preview_cache.pop(("ref-target", photo_name), None)
            self._preview_cache.pop(("ref-fitted", photo_name), None)
            return {"ok": True}

    def set_scene_skipped(self, scene_id: str, skipped: bool) -> dict:
        with self.lock:
            project = self._ensure_project()
            valid_ids = {s.id for s in project.scenes}
            if scene_id not in valid_ids:
                raise KeyError(f"scene not found: {scene_id}")
            current = set(self.meta.get("skipped_scenes", []))
            if skipped:
                current.add(scene_id)
            else:
                current.discard(scene_id)
            self.meta["skipped_scenes"] = sorted(current)
            self._save_meta()
            return {"ok": True, "skipped_scenes": self.meta["skipped_scenes"]}

    # ---- apply & export -----------------------------------------------------------------------
    def start_apply(self) -> dict:
        with self._job_lock:
            if self.job.get("state") == "running":
                raise RuntimeError("another job is already running")
            project = self._ensure_project()
            confirmed_names = set(self.meta.get("confirmed_references", []))
            skipped_scenes = set(self.meta.get("skipped_scenes", []))
            refs = [
                r
                for r in project.references()
                if r.name in confirmed_names and project.scene_of(r.name) not in skipped_scenes
            ]
            if not refs:
                raise ValueError("confirm at least one reference pair before applying to the album")
            total = len(project.album.photos)
            self._save_job(
                {
                    "state": "running",
                    "kind": "apply",
                    "stage": "preparing_references",
                    "stage_label": "preparing reference edits",
                    "i": 0,
                    "n": total,
                    "photo": "",
                    "indeterminate": True,
                    "error": None,
                    "updated_at": _now_iso(),
                }
            )

        threading.Thread(target=self._run_apply, args=(confirmed_names,), daemon=True).start()
        return self.job

    def _run_apply(self, confirmed_names: set[str]) -> None:
        with self.global_job_lock:
            try:
                project = self._ensure_project()
                skipped_scenes = set(self.meta.get("skipped_scenes", []))
                refs = [
                    r
                    for r in project.references()
                    if r.name in confirmed_names and project.scene_of(r.name) not in skipped_scenes
                ]
                if not refs:
                    raise RuntimeError("confirm at least one reference pair before applying to the album")

                total = len(project.album.photos)
                self._set_job(stage="preparing_references", stage_label="preparing reference edits", indeterminate=True, i=0, n=total, photo="")
                prop_refs = [make_reference(project.album, r.name, r.final, project.scene_of(r.name)) for r in refs]

                self._set_job(stage="propagating", stage_label="applying look across album", indeterminate=False, i=0, n=total, photo="")

                def prop_progress(i: int, n: int, name: str = ""):
                    self._set_job(stage="propagating", stage_label="applying look across album", indeterminate=False, i=i, n=n, photo=name)

                recipes = propagate(project.album, prop_refs, project.scenes, progress=prop_progress)

                # Clear stale export files so partial/complete counts reflect this exact run.
                if self.export_dir.exists():
                    shutil.rmtree(self.export_dir)
                photos_out = self.export_dir / "photos"
                recipes_out = self.export_dir / "recipes"
                preview_out = self.export_dir / "preview"
                photos_out.mkdir(parents=True, exist_ok=True)
                recipes_out.mkdir(parents=True, exist_ok=True)
                preview_out.mkdir(parents=True, exist_ok=True)

                files_map = output_names([p.name for p in project.album.photos], fmt="jpg")
                report: dict[str, dict] = {}
                failed: list[dict] = []
                exported_files: dict[str, str] = {}

                self._set_job(stage="exporting", stage_label="exporting full-resolution photos", indeterminate=False, i=0, n=total, photo="")

                for idx, p in enumerate(project.album.photos):
                    try:
                        recipe = recipes[p.name]
                        orig_img, out_img = render_photo(project.album, p.name, recipe, max_side=None, with_grain=False)
                        v = verify(orig_img, out_img)
                        if not v["ok"]:
                            raise RuntimeError(f"structure check failed for {p.name}")
                        out_img = add_grain(out_img, recipe.g("grain"), int(project.album.get(p.name).sha256[:8], 16) % (2**31))
                        out_name = files_map[p.name]
                        saved = save_image(out_img, photos_out / out_name, source=p.path, quality=95)
                        recipe.save(recipes_out / f"{Path(p.name).stem}.json")
                        # Save crisp preview for fast review UI loading.
                        (preview_out / f"{p.name}.after.jpg").write_bytes(_jpeg_bytes(out_img, PREVIEW_SIDE, quality=88))
                        (preview_out / f"{p.name}.thumb.jpg").write_bytes(_jpeg_bytes(out_img, THUMB_SIDE, quality=82))
                        report[p.name] = {
                            **v,
                            "size": [int(out_img.shape[1]), int(out_img.shape[0])],
                            "file": out_name,
                            "bytes": saved.stat().st_size,
                        }
                        exported_files[p.name] = out_name
                    except Exception as photo_err:  # noqa: BLE001
                        failed.append({"photo": p.name, "error": _lowercase_message(str(photo_err))})
                    self._set_job(
                        stage="exporting",
                        stage_label="exporting full-resolution photos",
                        indeterminate=False,
                        i=idx + 1,
                        n=total,
                        photo=p.name,
                    )

                (self.export_dir / "verification.json").write_text(json.dumps(report, indent=1))

                zip_ready = False
                zip_bytes = 0
                if exported_files:
                    self._set_job(stage="packaging", stage_label="packaging zip archive", indeterminate=True, photo="")
                    tmp_zip = self.zip_path.with_suffix(".tmp")
                    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                        for photo_name, out_name in exported_files.items():
                            full_path = photos_out / out_name
                            if full_path.is_file():
                                zf.write(full_path, arcname=out_name)
                    tmp_zip.replace(self.zip_path)
                    zip_ready = True
                    zip_bytes = self.zip_path.stat().st_size

                if len(exported_files) == total and not failed:
                    status = "complete"
                    err_msg = None
                elif exported_files:
                    status = "partial"
                    err_msg = f"exported {len(exported_files)} of {total} photos; {len(failed)} failed"
                else:
                    status = "failed"
                    err_msg = "no photos could be exported"

                with self.lock:
                    self._preview_cache = {k: v for k, v in self._preview_cache.items() if k[0] not in ("edited", "edited-thumb")}
                    self.meta["export"] = {
                        "status": status,
                        "exported_count": len(exported_files),
                        "total_count": total,
                        "failed": failed,
                        "files": exported_files,
                        "zip_ready": zip_ready,
                        "zip_bytes": zip_bytes,
                        "error": err_msg,
                        "updated_at": _now_iso(),
                    }
                    self._save_meta()

                if status == "failed":
                    self._set_job(state="error", stage="failed", stage_label="export failed", indeterminate=False, error=err_msg)
                else:
                    self._set_job(
                        state="done",
                        stage="done",
                        stage_label="album ready" if status == "complete" else "partial export ready",
                        indeterminate=False,
                        i=total,
                        n=total,
                        photo="",
                        error=err_msg,
                    )
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(traceback.format_exc())
                msg = "could not complete export"
                with self.lock:
                    self.meta["export"] = {
                        **_default_export_meta(),
                        "status": "failed",
                        "error": msg,
                        "updated_at": _now_iso(),
                    }
                    self._save_meta()
                self._set_job(state="error", indeterminate=False, error=msg)

    # ---- media serving ------------------------------------------------------------------------
    def media_jpeg(self, kind: str, name: str) -> bytes:
        imported_names = {entry["name"] for entry in self.meta["imported"]}
        if name not in imported_names:
            raise KeyError(f"photo not found: {name}")

        key = (kind, name)
        if key in self._preview_cache:
            return self._preview_cache[key]

        if kind == "thumb":
            thumb = self.thumbs_dir / f"{name}.jpg"
            if thumb.is_file():
                data = thumb.read_bytes()
            else:
                orig = self.originals_dir / name
                if not orig.is_file():
                    raise FileNotFoundError(f"photo not found: {name}")
                data = _jpeg_bytes(load_preview(orig, THUMB_SIDE), THUMB_SIDE, quality=82)
                thumb.write_bytes(data)
        elif kind == "orig":
            if self._project is not None and name in self._project.album.names:
                img = self._project.album.work_image(name)
                data = _jpeg_bytes(img, PREVIEW_SIDE, quality=88)
            else:
                orig = self.originals_dir / name
                if not orig.is_file():
                    raise FileNotFoundError(f"photo not found: {name}")
                data = _jpeg_bytes(load_preview(orig, PREVIEW_SIDE), PREVIEW_SIDE, quality=88)
        elif kind == "ref-target":
            project = self._ensure_project()
            stem = Path(project.album.get(name).name).stem
            target_path = project.ref_dir / f"{stem}.target.png"
            if not target_path.is_file():
                raise FileNotFoundError(f"reference target not found: {name}")
            img = np.asarray(Image.open(target_path).convert("RGB"), np.float32) / 255.0
            data = _jpeg_bytes(img, PREVIEW_SIDE, quality=88)
        elif kind == "ref-fitted":
            project = self._ensure_project()
            ref = project.reference(name)
            img = project.album.work_image(name)
            masks = project.album.masks(name).masks
            out = render_recipe(img, masks, ref.final if ref else Recipe())
            data = _jpeg_bytes(out, PREVIEW_SIDE, quality=88)
        elif kind == "edited":
            preview_file = self.export_dir / "preview" / f"{name}.after.jpg"
            if preview_file.is_file():
                data = preview_file.read_bytes()
            else:
                out_name = self.meta.get("export", {}).get("files", {}).get(name)
                if not out_name or not (self.export_dir / "photos" / out_name).is_file():
                    raise FileNotFoundError(f"edited photo not found: {name}")
                data = _jpeg_bytes(load_preview(self.export_dir / "photos" / out_name, PREVIEW_SIDE), PREVIEW_SIDE, quality=88)
        elif kind == "edited-thumb":
            preview_file = self.export_dir / "preview" / f"{name}.thumb.jpg"
            if preview_file.is_file():
                data = preview_file.read_bytes()
            else:
                return self.media_jpeg("thumb", name)
        else:
            raise KeyError(f"unknown media kind: {kind}")

        self._preview_cache[key] = data
        while len(self._preview_cache) > 96:
            self._preview_cache.pop(next(iter(self._preview_cache)))
        return data

    def preset_data(self) -> dict:
        export = self.meta.get("export", {})
        if export.get("status") not in ("complete", "partial"):
            raise RuntimeError("no presets yet. apply the album first.")
        project = self._ensure_project()
        exported = export.get("files", {})
        recipes: dict[str, Recipe] = {}
        for photo in project.album.photos:
            name = photo.name
            out_name = exported.get(name)
            recipe_path = self.export_dir / "recipes" / f"{Path(name).stem}.json"
            photo_path = self.export_dir / "photos" / out_name if out_name else None
            if photo_path is None or not photo_path.is_file() or not recipe_path.is_file():
                continue
            recipes[name] = Recipe.from_json(json.loads(recipe_path.read_text())).clamped()

        photos = {}
        for name, recipe in recipes.items():
            scene = project.scene_of(name)
            photos[name] = {
                "scene": scene,
                "role": "reference" if recipe.meta.get("role") == "reference" else "propagated",
                "summary": recipe.describe(12),
                "omissions": xmp_omissions(recipe),
                "recipe": recipe.to_json(),
            }

        scenes = {}
        for scene in project.scenes:
            reference = next(
                (
                    name
                    for name in scene.photos
                    if name in recipes and recipes[name].meta.get("role") == "reference"
                ),
                None,
            )
            if reference is not None:
                recipe = recipes[reference]
                source = "reference"
            else:
                scene_recipes = [recipes[name] for name in scene.photos if name in recipes]
                if not scene_recipes:
                    continue
                recipe = scene_recipe(scene_recipes)
                source = "average"
            scenes[scene.id] = {
                "source": source,
                "reference": reference,
                "summary": recipe.describe(12),
                "omissions": xmp_omissions(recipe),
                "recipe": recipe.to_json(),
            }
        return {"photos": photos, "scenes": scenes}

    def preset_download(self, kind: str, fmt: str, target: str) -> tuple[bytes, str, str]:
        data = self.preset_data()
        if kind == "photo":
            imported_names = {item["name"] for item in self.meta.get("imported", [])}
            if target not in imported_names:
                raise KeyError(f"photo not found: {target}")
            item = data["photos"].get(target)
            if item is None:
                raise KeyError(f"preset not found: {target}")
            title = Path(target).stem
            filename = f"{title} morph"
        elif kind == "scene":
            item = data["scenes"].get(target)
            if item is None:
                raise KeyError(f"scene not found: {target}")
            title = f"scene {target}"
            filename = title + " morph"
        else:
            raise KeyError("preset kind not found")

        recipe = Recipe.from_json(item["recipe"]).clamped()
        if fmt == "json":
            body = (json.dumps(recipe.to_json(), indent=2) + "\n").encode("utf-8")
            content_type, extension = "application/json", "json"
        elif fmt == "xmp":
            body = recipe_to_xmp(recipe, title).encode("utf-8")
            content_type, extension = "application/rdf+xml", "xmp"
        elif fmt == "cube":
            body = recipe_to_cube(recipe, title).encode("utf-8")
            content_type, extension = "text/plain", "cube"
        else:
            raise KeyError("preset format not found")
        return body, content_type, f"{filename}.{extension}"

    def preset_archive(self) -> bytes:
        data = self.preset_data()
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            def add_preset(base: str, title: str, recipe_data: dict) -> None:
                recipe = Recipe.from_json(recipe_data).clamped()
                zf.writestr(f"json/{base}.json", json.dumps(recipe.to_json(), indent=2) + "\n")
                zf.writestr(f"lightroom/{base}.xmp", recipe_to_xmp(recipe, title))
                zf.writestr(f"luts/{base}.cube", recipe_to_cube(recipe, title))

            for name, item in data["photos"].items():
                add_preset(f"{Path(name).stem} morph", Path(name).stem, item["recipe"])
            for scene_id, item in data["scenes"].items():
                title = f"scene {scene_id}"
                add_preset(title + " morph", title, item["recipe"])
            readme = (
                "morph preset exports\n\n"
                "json/ contains morph recipes for use with morph.\n"
                "lightroom/ contains lightroom classic and camera raw presets.\n"
                "luts/ contains 3d lookup tables.\n\n"
                "to import:\n"
                "lightroom classic: develop → presets → + → import presets.\n"
                "camera raw: presets → import profiles & presets.\n"
                "luts: photoshop color lookup / capture one / davinci.\n\n"
                "lightroom classic and camera raw presets are approximate; morph renders differently from adobe. "
                "luts include tone and colour only; local and detail adjustments are not included.\n"
            )
            zf.writestr("readme.txt", readme)
        return archive.getvalue()

    # ---- serialized state ---------------------------------------------------------------------
    def state(self) -> dict:
        with self.lock:
            p = self._project
            confirmed = set(self.meta.get("confirmed_references", []))
            skipped_scenes = list(self.meta.get("skipped_scenes", []))
            skipped_scene_set = set(skipped_scenes)
            scenes_data = None
            photos_data: dict[str, dict] = {}
            references_data: dict[str, dict] = {}

            if p is not None:
                refs = {r.name: r for r in p.references()}
                scenes_data = []
                for s in p.scenes:
                    scene_refs = [n for n in s.photos if n in refs and n in confirmed]
                    scenes_data.append(
                        {
                            "id": s.id,
                            "photos": list(s.photos),
                            "representative": s.representative,
                            "label": s.label,
                            "skipped": s.id in skipped_scenes,
                            "has_confirmed_reference": bool(scene_refs),
                            "reference_count": len(scene_refs),
                        }
                    )
                for ph in p.album.photos:
                    photos_data[ph.name] = {
                        "name": ph.name,
                        "scene": p.scene_of(ph.name),
                        "width": ph.width,
                        "height": ph.height,
                        "faces": len(ph.faces),
                    }
                for n, r in refs.items():
                    edit_name = r.source.split(":", 1)[1] if r.source.startswith("hand-edit:") else r.source
                    references_data[n] = {
                        "name": r.name,
                        "scene": p.scene_of(r.name),
                        "source": r.source,
                        "edit_filename": edit_name,
                        "confirmed": n in confirmed,
                        "guard": r.guard,
                        "fit": r.fit,
                    }

            return {
                "id": self.root.name,
                "created_at": self.meta.get("created_at"),
                "imported": list(self.meta.get("imported", [])),
                "unreadable": list(self.meta.get("unreadable", [])),
                "analyzed": p is not None,
                "scenes": scenes_data,
                "photos": photos_data,
                "references": references_data,
                "confirmed_reference_count": sum(
                    1 for r in references_data.values() if r["confirmed"] and r["scene"] not in skipped_scene_set
                ),
                "skipped_scenes": skipped_scenes,
                "export": dict(self.meta.get("export", _default_export_meta())),
                "job": dict(self.job),
            }


class Workspace:
    """Manages isolated album project directories under ``data_dir``."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models = _ModelPool()
        self.global_job_lock = threading.Lock()
        self._lock = threading.Lock()
        self._sessions: dict[str, ProjectSession] = {}

    def create_project(self) -> ProjectSession:
        pid = f"album-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        with self._lock:
            sess = ProjectSession(self.data_dir / pid, self.models, self.global_job_lock)
            self._sessions[pid] = sess
            return sess

    def get_project(self, pid: str) -> ProjectSession:
        if not pid or "/" in pid or "\\" in pid or pid in (".", ".."):
            raise KeyError("invalid project id")
        with self._lock:
            if pid in self._sessions:
                return self._sessions[pid]
            root = (self.data_dir / pid).resolve()
            if not root.is_relative_to(self.data_dir) or not root.is_dir():
                raise KeyError(f"project not found: {pid}")
            sess = ProjectSession(root, self.models, self.global_job_lock)
            self._sessions[pid] = sess
            return sess

    def list_projects(self) -> list[dict]:
        out = []
        for p in sorted(self.data_dir.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
            if p.is_dir() and (p / "studio_meta.json").is_file():
                try:
                    sess = self.get_project(p.name)
                    st = sess.state()
                    out.append(
                        {
                            "id": st["id"],
                            "created_at": st["created_at"],
                            "photo_count": len(st["imported"]),
                            "analyzed": st["analyzed"],
                            "export_status": st["export"]["status"],
                        }
                    )
                except Exception:  # noqa: BLE001
                    continue
        return out


class ReactStudioHandler(BaseHTTPRequestHandler):
    workspace: Workspace = None  # type: ignore

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, ctype: str = "application/json", code: int = 200, extra_headers: dict[str, str] | None = None):
        if code >= 400 and not getattr(self, "_body_read", False):
            self._drain_body()
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _drain_body(self) -> None:
        """Consume unread request body before error responses to avoid TCP RST in proxies."""
        self._body_read = True
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return
        if n <= 0 or n > 64 * 1024 * 1024:
            return
        remaining = n
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)

    def _attachment_disposition(self, filename: str) -> str:
        clean = "".join(char for char in filename if ord(char) >= 32 and ord(char) != 127)
        fallback = clean.encode("ascii", "ignore").decode("ascii").replace("\\", "\\\\").replace('"', '\\"')
        return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename, safe='')}"

    def _json(self, obj, code: int = 200):
        self._send(json.dumps(obj).encode("utf-8"), "application/json", code)

    def _trusted(self) -> bool:
        """Allow loopback / localhost hosts and matching or loopback origins (Vite dev proxy)."""
        host = urlparse("//" + self.headers.get("Host", "")).hostname or ""
        if host != "localhost":
            try:
                if not ipaddress.ip_address(host).is_loopback:
                    return False
            except ValueError:
                return False
        origin = self.headers.get("Origin")
        if origin:
            o_host = urlparse(origin).hostname or ""
            if o_host != "localhost":
                try:
                    if not ipaddress.ip_address(o_host).is_loopback:
                        return False
                except ValueError:
                    return False
        return True

    def _read_body(self) -> bytes:
        self._body_read = True
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            chunks: list[bytes] = []
            while True:
                line = self.rfile.readline()
                if not line:
                    raise ConnectionResetError("incomplete chunked request body")
                size = int(line.split(b";", 1)[0].strip(), 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline()
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                chunk = self.rfile.read(size)
                if len(chunk) < size:
                    raise ConnectionResetError("incomplete chunked request body")
                chunks.append(chunk)
                if len(self.rfile.read(2)) < 2:
                    raise ConnectionResetError("incomplete chunked request body")
            return b"".join(chunks)
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0:
            return b""
        data = self.rfile.read(n)
        if len(data) < n:
            raise ConnectionResetError("incomplete request body")
        return data

    def _read_json(self) -> dict:
        raw = self._read_body()
        return json.loads(raw) if raw else {}

    def _fail(self, e: Exception):
        if isinstance(e, KeyError):
            msg = str(e.args[0]) if e.args else str(e)
            return self._json({"error": _lowercase_message(msg)}, 404)
        if isinstance(e, FileNotFoundError):
            return self._json({"error": "file not found"}, 404)
        if isinstance(e, (ValueError, json.JSONDecodeError)):
            return self._json({"error": _lowercase_message(str(e))}, 422)
        if isinstance(e, RuntimeError):
            return self._json({"error": _lowercase_message(str(e))}, 409)
        sys.stderr.write(traceback.format_exc())
        return self._json({"error": "internal server error"}, 500)

    def do_GET(self):
        self._body_read = True
        if not self._trusted():
            return self._json({"error": "forbidden"}, 403)
        try:
            self._handle_get()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def do_POST(self):
        self._body_read = False
        if not self._trusted():
            return self._json({"error": "forbidden"}, 403)
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def do_DELETE(self):
        self._body_read = False
        if not self._trusted():
            return self._json({"error": "forbidden"}, 403)
        try:
            self._handle_delete()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def _handle_get(self):
        ws = self.workspace
        u = urlparse(self.path)
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]

        if u.path == "/api/health":
            return self._json({"ok": True})
        if u.path == "/api/formats":
            return self._json({"extensions": sorted(IMAGE_SUFFIXES)})
        if u.path == "/api/projects":
            return self._json({"projects": ws.list_projects()})

        if len(parts) >= 3 and parts[0] == "api" and parts[1] == "projects":
            sess = ws.get_project(parts[2])
            if len(parts) == 3:
                return self._json(sess.state())
            if len(parts) == 4 and parts[3] == "job":
                return self._json(sess.job)
            if len(parts) == 4 and parts[3] == "export.zip":
                exp = sess.meta.get("export", {})
                if not exp.get("zip_ready") or not sess.zip_path.is_file():
                    return self._json({"error": "no export archive available yet"}, 409)
                suffix = "partial" if exp.get("status") == "partial" else "edited"
                fname = f"{sess.root.name}-{suffix}.zip"
                return self._send(
                    sess.zip_path.read_bytes(),
                    "application/zip",
                    200,
                    {"Content-Disposition": f'attachment; filename="{fname}"'},
                )
            if len(parts) == 4 and parts[3] == "presets":
                return self._json(sess.preset_data())
            if len(parts) == 4 and parts[3] == "presets.zip":
                return self._send(
                    sess.preset_archive(),
                    "application/zip",
                    extra_headers={"Content-Disposition": self._attachment_disposition(f"{sess.root.name}-presets.zip")},
                )
            if len(parts) == 7 and parts[3] == "presets":
                body, content_type, filename = sess.preset_download(parts[4], parts[5], parts[6])
                return self._send(
                    body,
                    content_type,
                    extra_headers={"Content-Disposition": self._attachment_disposition(filename)},
                )
            if len(parts) >= 6 and parts[3] == "media":
                kind = parts[4]
                name = "/".join(parts[5:])
                return self._send(sess.media_jpeg(kind, name), "image/jpeg")

        return self._json({"error": "not found"}, 404)

    def _handle_post(self):
        ws = self.workspace
        u = urlparse(self.path)
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]

        if u.path == "/api/projects":
            sess = ws.create_project()
            return self._json(sess.state(), 201)

        if len(parts) >= 4 and parts[0] == "api" and parts[1] == "projects":
            sess = ws.get_project(parts[2])
            action = parts[3]
            if action == "photos" and len(parts) == 4:
                raw_name = unquote(self.headers.get("X-Filename", "photo.jpg"))
                upload_id = self.headers.get("X-Upload-Id") or None
                data = self._read_body()
                res = sess.import_photo(raw_name, data, upload_id=upload_id)
                return self._json(res, 200 if res["ok"] else 422)
            if action == "analyze" and len(parts) == 4:
                return self._json(sess.start_analysis())
            if action == "references" and len(parts) == 4:
                photo_name = unquote(self.headers.get("X-Photo-Name", ""))
                edit_name = unquote(self.headers.get("X-Filename", "edit.jpg"))
                if not photo_name:
                    raise ValueError("missing target photo name")
                data = self._read_body()
                return self._json(sess.upload_reference(photo_name, edit_name, data))
            if action == "references" and len(parts) == 5 and parts[4] == "confirm":
                body = self._read_json()
                return self._json(sess.confirm_reference(str(body.get("photo", ""))))
            if action == "scenes" and len(parts) == 5 and parts[4] == "skip":
                body = self._read_json()
                return self._json(sess.set_scene_skipped(str(body.get("scene_id", "")), bool(body.get("skipped", True))))
            if action == "apply" and len(parts) == 4:
                return self._json(sess.start_apply())

        return self._json({"error": "not found"}, 404)

    def _handle_delete(self):
        ws = self.workspace
        u = urlparse(self.path)
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]

        if len(parts) >= 5 and parts[0] == "api" and parts[1] == "projects" and parts[3] == "references":
            sess = ws.get_project(parts[2])
            photo_name = "/".join(parts[4:])
            return self._json(sess.remove_reference(photo_name))

        return self._json({"error": "not found"}, 404)


class _StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def make_server(data_dir: str | Path, host: str = "127.0.0.1", port: int = 8643) -> ThreadingHTTPServer:
    workspace = Workspace(data_dir)

    class _BoundHandler(ReactStudioHandler):
        pass

    _BoundHandler.workspace = workspace
    return _StudioHTTPServer((host, port), _BoundHandler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the local Morph React Studio API server on loopback.")
    parser.add_argument("--host", default="127.0.0.1", help="loopback bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MORPH_API_PORT", "8643")), help="port (default 8643)")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("MORPH_STUDIO_DATA_DIR", "runs/react-studio"),
        help="directory where each album project is stored",
    )
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        raise SystemExit("react studio api only binds to loopback")
    srv = make_server(args.data_dir, args.host, args.port)
    print(f"morph react studio api listening on http://{args.host}:{args.port} (data: {Path(args.data_dir).resolve()})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
