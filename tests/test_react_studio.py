import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from morph import react_studio
from morph.scenes import Scene


def _make_jpeg(color: tuple[int, int, int], size=(120, 90), accent: tuple[int, int, int] = (220, 180, 140)) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    arr[20:70, 30:90] = accent
    # Add mild texture so structure_ncc / edge_f1 checks are well-defined.
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    pattern = ((np.sin(xx * 0.25) + np.cos(yy * 0.25)) * 12).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + pattern[..., None], 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _warm_edit(raw_jpeg: bytes) -> bytes:
    img = np.asarray(Image.open(io.BytesIO(raw_jpeg)).convert("RGB"), dtype=np.float32) / 255.0
    out = img.copy()
    out[..., 0] = np.clip(out[..., 0] * 1.15 + 0.03, 0, 1)
    out[..., 1] = np.clip(out[..., 1] * 1.04 + 0.01, 0, 1)
    out[..., 2] = np.clip(out[..., 2] * 0.88, 0, 1)
    buf = io.BytesIO()
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _two_scene_album(req, wait_job, monkeypatch):
    monkeypatch.setattr(
        react_studio,
        "cluster",
        lambda album, threshold=0.4: [
            Scene("scene-01", ["a.jpg"], "a.jpg"),
            Scene("scene-02", ["b.jpg"], "b.jpg"),
        ],
    )
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    same_photo = _make_jpeg((45, 55, 70))
    photos = {
        "a.jpg": same_photo,
        "b.jpg": same_photo,
    }
    for name, data in photos.items():
        code, _, _ = req("POST", f"/api/projects/{pid}/photos", data, {"X-Filename": name})
        assert code == 200
    req("POST", f"/api/projects/{pid}/analyze")
    assert wait_job(pid, "analyze")["state"] == "done"
    return pid, photos


def _add_confirmed_reference(req, pid, name, data):
    code, result, _ = req(
        "POST",
        f"/api/projects/{pid}/references",
        _warm_edit(data),
        {"X-Photo-Name": name, "X-Filename": f"{name}.edit.jpg"},
    )
    assert code == 200, result
    code, result, _ = req("POST", f"/api/projects/{pid}/references/confirm", {"photo": name})
    assert code == 200 and result["confirmed"]


def test_attachment_disposition_removes_control_characters():
    handler = object.__new__(react_studio.ReactStudioHandler)
    header = handler._attachment_disposition("portrait\r\nX-Test: 1.jpg")
    assert "\r" not in header and "\n" not in header
    assert "%0D%0A" in header


def test_preset_routes_and_archive(api_server, monkeypatch):
    req, wait_job, _ = api_server
    pid, photos = _two_scene_album(req, wait_job, monkeypatch)

    code, error, _ = req("GET", f"/api/projects/{pid}/presets")
    assert code == 409
    assert error["error"] == "no presets yet. apply the album first."

    _add_confirmed_reference(req, pid, "a.jpg", photos["a.jpg"])
    req("POST", f"/api/projects/{pid}/apply")
    assert wait_job(pid, "apply")["state"] == "done"

    code, data, _ = req("GET", f"/api/projects/{pid}/presets")
    assert code == 200
    assert set(data["photos"]) == {"a.jpg", "b.jpg"}
    assert data["photos"]["a.jpg"]["role"] == "reference"
    assert data["photos"]["b.jpg"]["role"] == "propagated"
    assert data["photos"]["a.jpg"]["scene"] == "scene-01"
    assert data["scenes"]["scene-01"]["source"] == "reference"
    assert data["scenes"]["scene-01"]["reference"] == "a.jpg"
    assert data["scenes"]["scene-02"]["source"] == "average"
    assert data["scenes"]["scene-02"]["recipe"]["meta"]["photos"] == 1
    assert set(data["photos"]["a.jpg"]) == {"scene", "role", "summary", "omissions", "recipe"}

    encoded_name = urllib.parse.quote("a.jpg", safe="")
    code, json_data, headers = req("GET", f"/api/projects/{pid}/presets/photo/json/{encoded_name}")
    assert code == 200
    assert headers.get("Content-Type", "").startswith("application/json")
    assert 'filename="a morph.json"' in headers.get("Content-Disposition", "")
    assert json_data["global"] == data["photos"]["a.jpg"]["recipe"]["global"]

    code, xmp, headers = req("GET", f"/api/projects/{pid}/presets/photo/xmp/{encoded_name}")
    assert code == 200
    assert headers.get("Content-Type", "").startswith("application/rdf+xml")
    ET.fromstring(xmp)
    assert 'filename="a morph.xmp"' in headers.get("Content-Disposition", "")

    code, cube, headers = req("GET", f"/api/projects/{pid}/presets/photo/cube/{encoded_name}")
    assert code == 200
    assert headers.get("Content-Type", "").startswith("text/plain")
    assert cube.startswith(b'TITLE "a"')
    assert b"LUT_3D_SIZE 33" in cube
    assert 'filename="a morph.cube"' in headers.get("Content-Disposition", "")

    code, _, _ = req("GET", f"/api/projects/{pid}/presets/photo/json/missing.jpg")
    assert code == 404

    code, archive, _ = req("GET", f"/api/projects/{pid}/presets.zip")
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = set(zf.namelist())
        assert "json/a morph.json" in names
        assert "lightroom/a morph.xmp" in names
        assert "luts/a morph.cube" in names
        assert "json/scene scene-01 morph.json" in names
        assert "lightroom/scene scene-01 morph.xmp" in names
        assert "luts/scene scene-01 morph.cube" in names
        assert "json/scene scene-02 morph.json" in names
        assert "readme.txt" in names
        for folder in ("json/", "lightroom/", "luts/"):
            assert any(name.startswith(folder) for name in names)
        readme = zf.read("readme.txt").decode("utf-8")
        assert readme == readme.lower()
        assert "develop → presets → + → import presets" in readme


def test_preset_sources_follow_exported_recipes_after_skipping_reference(api_server, monkeypatch):
    req, wait_job, _ = api_server
    pid, photos = _two_scene_album(req, wait_job, monkeypatch)
    _add_confirmed_reference(req, pid, "a.jpg", photos["a.jpg"])
    req("POST", f"/api/projects/{pid}/apply")
    assert wait_job(pid, "apply")["state"] == "done"

    code, before, _ = req("GET", f"/api/projects/{pid}/presets")
    assert code == 200
    original_recipe = before["scenes"]["scene-01"]["recipe"]
    assert before["scenes"]["scene-01"]["source"] == "reference"

    code, state, _ = req("GET", f"/api/projects/{pid}")
    assert code == 200
    reference_scene = next(scene["id"] for scene in state["scenes"] if "a.jpg" in scene["photos"])
    code, _, _ = req("POST", f"/api/projects/{pid}/scenes/skip", {"scene_id": reference_scene})
    assert code == 200

    code, after, _ = req("GET", f"/api/projects/{pid}/presets")
    assert code == 200
    assert after["photos"]["a.jpg"]["role"] == "reference"
    assert after["scenes"]["scene-01"]["source"] == "reference"
    assert after["scenes"]["scene-01"]["recipe"] == original_recipe


@pytest.fixture
def api_server(tmp_path, fake_models):
    srv = react_studio.make_server(tmp_path / "studio-data", "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def req(method: str, path: str, body=None, headers=None):
        hdrs = dict(headers or {})
        if isinstance(body, dict):
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        else:
            data = body
        r = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                raw = resp.read()
                ctype = resp.headers.get("Content-Type", "")
                if ctype.startswith("application/json"):
                    return resp.status, json.loads(raw), resp.headers
                return resp.status, raw, resp.headers
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw), e.headers
            except Exception:
                return e.code, raw, e.headers

    def wait_job(pid: str, kind: str):
        for _ in range(600):
            _, job, _ = req("GET", f"/api/projects/{pid}/job")
            if job.get("kind") == kind and job.get("state") != "running":
                return job
            time.sleep(0.05)
        raise TimeoutError(f"job {kind} timed out")

    yield req, wait_job, tmp_path / "studio-data"
    srv.shutdown()


def test_full_react_studio_backend_flow(api_server, monkeypatch, capsys):
    req, wait_job, data_dir = api_server

    code, health, _ = req("GET", "/api/health")
    assert code == 200 and health["ok"] is True

    # Create project
    code, proj, _ = req("POST", "/api/projects")
    assert code == 201
    pid = proj["id"]
    assert proj["imported"] == []
    assert proj["analyzed"] is False

    # Import valid JPEGs, including a duplicate filename, plus an unreadable file
    img1 = _make_jpeg((45, 55, 70), (160, 120), (210, 175, 145))
    img2 = _make_jpeg((50, 60, 75), (160, 120), (205, 170, 140))
    img3 = _make_jpeg((195, 185, 160), (140, 100), (90, 120, 160))

    c, r1, _ = req("POST", f"/api/projects/{pid}/photos", img1, {"X-Filename": "DSC_001.jpg"})
    assert c == 200 and r1["ok"] is True and r1["photo"]["name"] == "DSC_001.jpg"

    # Duplicate filename should be disambiguated without losing the photo
    c, r2, _ = req("POST", f"/api/projects/{pid}/photos", img2, {"X-Filename": "DSC_001.jpg"})
    assert c == 200 and r2["ok"] is True and r2["photo"]["name"] == "DSC_001-2.jpg"

    c, r3, _ = req("POST", f"/api/projects/{pid}/photos", img3, {"X-Filename": "Bright_Room.JPG"})
    assert c == 200 and r3["ok"] is True and r3["photo"]["name"] == "Bright_Room.JPG"

    # Corrupt JPEG upload should fail with 422 and be recorded in unreadable
    c, bad, _ = req("POST", f"/api/projects/{pid}/photos", b"not-a-jpeg", {"X-Filename": "Corrupt_File.jpg"})
    assert c == 422 and bad["ok"] is False and bad["filename"] == "Corrupt_File.jpg"
    assert bad["error"] == bad["error"].lower()

    # Unsupported extension
    c, bad2, _ = req("POST", f"/api/projects/{pid}/photos", b"hello", {"X-Filename": "Notes.txt"})
    assert c == 422 and bad2["filename"] == "Notes.txt"

    # Originals must remain byte-for-byte intact
    assert (data_dir / pid / "originals" / "DSC_001.jpg").read_bytes() == img1
    assert (data_dir / pid / "originals" / "DSC_001-2.jpg").read_bytes() == img2
    assert (data_dir / pid / "originals" / "Bright_Room.JPG").read_bytes() == img3

    # Thumbnail available immediately after import
    c, thumb, _ = req("GET", f"/api/projects/{pid}/media/thumb/DSC_001.jpg")
    assert c == 200 and thumb[:2] == b"\xff\xd8"

    # Analyze & group
    c, job, _ = req("POST", f"/api/projects/{pid}/analyze")
    assert c == 200 and job["kind"] == "analyze"
    done = wait_job(pid, "analyze")
    assert done["state"] == "done", done

    _, st, _ = req("GET", f"/api/projects/{pid}")
    assert st["analyzed"] is True
    assert len(st["scenes"]) >= 1
    assert len(st["unreadable"]) == 2

    # Applying without a confirmed reference should fail cleanly
    c, err, _ = req("POST", f"/api/projects/{pid}/apply")
    assert c == 422 and "confirm at least one reference" in err["error"]

    # Upload a corrupt reference edit -> 422
    def fail_decode(*_args):
        raise OSError("could not read /tmp/upload.jpg")

    with monkeypatch.context() as patch:
        patch.setattr(react_studio, "load_rgb_bytes", fail_decode)
        c, err, _ = req(
            "POST",
            f"/api/projects/{pid}/references",
            b"broken-bytes",
            {"X-Photo-Name": "DSC_001.jpg", "X-Filename": "BadEdit.jpg"},
        )
    message = err["error"]
    assert c == 422 and message == "could not decode BadEdit.jpg: unsupported or corrupt image file"
    assert "/tmp" not in message
    assert "could not read /tmp/upload.jpg" in capsys.readouterr().err

    # Upload valid reference edit for DSC_001.jpg
    edit1 = _warm_edit(img1)
    c, ref_res, _ = req(
        "POST",
        f"/api/projects/{pid}/references",
        edit1,
        {"X-Photo-Name": "DSC_001.jpg", "X-Filename": "DSC_001_edit.jpg"},
    )
    assert c == 200 and ref_res["ok"] is True and ref_res["confirmed"] is False

    # Confirm the reference pair
    c, conf, _ = req("POST", f"/api/projects/{pid}/references/confirm", {"photo": "DSC_001.jpg"})
    assert c == 200 and conf["confirmed"] is True

    # Skip another scene if multiple scenes exist
    if len(st["scenes"]) > 1:
        reference_scene = st["photos"]["DSC_001.jpg"]["scene"]
        other_scene = next(scene["id"] for scene in st["scenes"] if scene["id"] != reference_scene)
        c, sk, _ = req("POST", f"/api/projects/{pid}/scenes/skip", {"scene_id": other_scene, "skipped": True})
        assert c == 200 and other_scene in sk["skipped_scenes"]

    # Apply & export
    c, job, _ = req("POST", f"/api/projects/{pid}/apply")
    assert c == 200 and job["kind"] == "apply"
    done = wait_job(pid, "apply")
    assert done["state"] == "done", done

    _, st2, _ = req("GET", f"/api/projects/{pid}")
    assert st2["export"]["status"] == "complete"
    assert st2["export"]["exported_count"] == 3
    assert st2["export"]["zip_ready"] is True

    # Download ZIP and verify all 3 full-res decodable images at source dimensions
    c, zip_bytes, headers = req("GET", f"/api/projects/{pid}/export.zip")
    assert c == 200
    assert "-edited.zip" in headers.get("Content-Disposition", "")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert len(names) == 3
        for fname in names:
            im = Image.open(io.BytesIO(zf.read(fname)))
            im.load()
            if fname.startswith("Bright_Room"):
                assert im.size == (140, 100)
            else:
                assert im.size == (160, 120)

    # Originals still intact after export
    assert (data_dir / pid / "originals" / "DSC_001.jpg").read_bytes() == img1
    assert (data_dir / pid / "originals" / "DSC_001-2.jpg").read_bytes() == img2
    assert (data_dir / pid / "originals" / "Bright_Room.JPG").read_bytes() == img3


def test_partial_export_distinguished(api_server, monkeypatch):
    req, wait_job, _ = api_server
    _, proj, _ = req("POST", "/api/projects")
    pid = proj["id"]

    img1 = _make_jpeg((50, 60, 75), (120, 90))
    img2 = _make_jpeg((60, 70, 85), (120, 90))
    req("POST", f"/api/projects/{pid}/photos", img1, {"X-Filename": "a.jpg"})
    req("POST", f"/api/projects/{pid}/photos", img2, {"X-Filename": "b.jpg"})

    req("POST", f"/api/projects/{pid}/analyze")
    assert wait_job(pid, "analyze")["state"] == "done"

    req("POST", f"/api/projects/{pid}/references", _warm_edit(img1), {"X-Photo-Name": "a.jpg", "X-Filename": "a_edit.jpg"})
    req("POST", f"/api/projects/{pid}/references/confirm", {"photo": "a.jpg"})

    orig_render = react_studio.render_photo

    def flaky_render(album, name, recipe, max_side=None, with_grain=True):
        if name == "b.jpg":
            raise RuntimeError("simulated export failure")
        return orig_render(album, name, recipe, max_side=max_side, with_grain=with_grain)

    monkeypatch.setattr(react_studio, "render_photo", flaky_render)

    req("POST", f"/api/projects/{pid}/apply")
    done = wait_job(pid, "apply")
    assert done["state"] == "done"

    _, st, _ = req("GET", f"/api/projects/{pid}")
    assert st["export"]["status"] == "partial"
    assert st["export"]["exported_count"] == 1
    assert st["export"]["total_count"] == 2
    assert len(st["export"]["failed"]) == 1 and st["export"]["failed"][0]["photo"] == "b.jpg"

    c, _, headers = req("GET", f"/api/projects/{pid}/export.zip")
    assert c == 200 and "-partial.zip" in headers.get("Content-Disposition", "")


def test_apply_rejects_only_reference_from_skipped_scene(api_server, monkeypatch):
    req, wait_job, _ = api_server
    pid, photos = _two_scene_album(req, wait_job, monkeypatch)
    _add_confirmed_reference(req, pid, "a.jpg", photos["a.jpg"])
    _, state, _ = req("GET", f"/api/projects/{pid}")
    skipped_scene = next(scene["id"] for scene in state["scenes"] if "a.jpg" in scene["photos"])
    code, _, _ = req("POST", f"/api/projects/{pid}/scenes/skip", {"scene_id": skipped_scene})
    assert code == 200
    _, skipped_state, _ = req("GET", f"/api/projects/{pid}")
    assert skipped_state["confirmed_reference_count"] == 0

    code, error, _ = req("POST", f"/api/projects/{pid}/apply")
    assert code == 422
    assert "confirm at least one reference pair" in error["error"]


def test_apply_excludes_references_from_skipped_scenes(api_server, monkeypatch):
    req, wait_job, _ = api_server
    pid, photos = _two_scene_album(req, wait_job, monkeypatch)
    _add_confirmed_reference(req, pid, "a.jpg", photos["a.jpg"])
    _add_confirmed_reference(req, pid, "b.jpg", photos["b.jpg"])
    _, state, _ = req("GET", f"/api/projects/{pid}")
    skipped_scene = next(scene["id"] for scene in state["scenes"] if "a.jpg" in scene["photos"])
    code, _, _ = req("POST", f"/api/projects/{pid}/scenes/skip", {"scene_id": skipped_scene})
    assert code == 200

    used_references = []
    monkeypatch.setattr(
        react_studio,
        "make_reference",
        lambda _album, name, _recipe, _scene: SimpleNamespace(name=name),
    )

    def stop_before_export(_album, refs, _scenes, progress=None):
        used_references.extend(ref.name for ref in refs)
        raise RuntimeError("stop after checking references")

    monkeypatch.setattr(react_studio, "propagate", stop_before_export)
    code, job, _ = req("POST", f"/api/projects/{pid}/apply")
    assert code == 200 and job["kind"] == "apply"
    assert wait_job(pid, "apply")["state"] == "error"
    assert used_references == ["b.jpg"]


def test_recovery_clears_zip_ready_when_archive_is_missing(api_server):
    req, _, data_dir = api_server
    _, project, _ = req("POST", "/api/projects")
    meta_path = data_dir / project["id"] / "studio_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["export"] = {
        **react_studio._default_export_meta(),
        "status": "complete",
        "zip_ready": True,
        "zip_bytes": 123,
    }
    meta_path.write_text(json.dumps(meta))

    restarted = react_studio.Workspace(data_dir).get_project(project["id"])

    assert restarted.meta["export"]["zip_ready"] is False
    assert restarted.meta["export"]["status"] == "failed"
    assert restarted.meta["export"]["error"] == "previous export was interrupted; please run this step again"


def test_loopback_security(api_server):
    req, _, _ = api_server
    code, _, _ = req("GET", "/api/health", headers={"Host": "evil.example"})
    assert code == 403
    code, _, _ = req("GET", "/api/health", headers={"Origin": "http://evil.example"})
    assert code == 403


def test_media_rejects_unimported_and_traversal_names(api_server):
    req, _, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    req("POST", f"/api/projects/{pid}/photos", _make_jpeg((45, 55, 70)), {"X-Filename": "photo.jpg"})

    code, _, _ = req("GET", f"/api/projects/{pid}/media/orig/..%2F..%2Fstudio_meta.json")
    assert code == 404

    code, _, _ = req("GET", f"/api/projects/{pid}/media/orig/unknown.jpg")
    assert code == 404


def test_import_after_analysis_is_rejected(api_server):
    req, wait_job, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    req("POST", f"/api/projects/{pid}/photos", _make_jpeg((45, 55, 70)), {"X-Filename": "photo.jpg"})
    req("POST", f"/api/projects/{pid}/analyze")
    assert wait_job(pid, "analyze")["state"] == "done"

    code, error, _ = req(
        "POST",
        f"/api/projects/{pid}/photos",
        _make_jpeg((55, 65, 80)),
        {"X-Filename": "late.jpg"},
    )
    assert code == 409
    assert error["error"] == "this album is already grouped. start a new album to add more photos."


def test_import_disambiguates_same_stem_photos(api_server):
    req, _, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    code, jpeg, _ = req(
        "POST",
        f"/api/projects/{pid}/photos",
        _make_jpeg((45, 55, 70)),
        {"X-Filename": "a.jpg"},
    )
    assert code == 200 and jpeg["photo"]["name"] == "a.jpg"

    png = io.BytesIO()
    Image.open(io.BytesIO(_make_jpeg((55, 65, 80)))).save(png, format="PNG")
    code, other, _ = req(
        "POST",
        f"/api/projects/{pid}/photos",
        png.getvalue(),
        {"X-Filename": "a.png"},
    )
    assert code == 200 and other["photo"]["name"] == "a-1.png"
    assert Path(jpeg["photo"]["name"]).stem.lower() != Path(other["photo"]["name"]).stem.lower()


def test_disambiguate_preserves_raw_raster_camera_pairs():
    raw_file = Path("x.NEF")
    stored_name = react_studio._disambiguate_name(
        {"x.nef"},
        "x.jpg",
        {"x"},
        [raw_file],
    )

    assert stored_name == "x.jpg"


def test_renamed_raster_stem_does_not_pair_with_raw_import(api_server, monkeypatch):
    req, _, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    photo = _make_jpeg((45, 55, 70))
    req("POST", f"/api/projects/{pid}/photos", photo, {"X-Filename": "a.jpg"})

    png = io.BytesIO()
    Image.open(io.BytesIO(photo)).save(png, format="PNG")
    code, result, _ = req(
        "POST",
        f"/api/projects/{pid}/photos",
        png.getvalue(),
        {"X-Filename": "a.png"},
    )
    assert code == 200 and result["photo"]["name"] == "a-1.png"

    original_read_info = react_studio.read_info
    original_load_preview = react_studio.load_preview

    def read_info(path):
        if Path(path).suffix.lower() == ".nef":
            return SimpleNamespace(width=120, height=90, sha256="fake-raw")
        return original_read_info(path)

    def load_preview(path, max_side):
        if Path(path).suffix.lower() == ".nef":
            return np.zeros((16, 16, 3), dtype=np.uint8)
        return original_load_preview(path, max_side)

    monkeypatch.setattr(react_studio, "read_info", read_info)
    monkeypatch.setattr(react_studio, "load_preview", load_preview)
    code, raw, _ = req(
        "POST",
        f"/api/projects/{pid}/photos",
        b"fake raw bytes",
        {"X-Filename": "a-1.NEF"},
    )

    assert code == 200
    assert raw["photo"]["name"] == "a-1-1.NEF"
    assert Path(raw["photo"]["name"]).stem.lower() != Path(result["photo"]["name"]).stem.lower()


def test_remove_reference_preserves_dotted_stem_reference(api_server):
    req, wait_job, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    photos = {
        "portrait.jpg": _make_jpeg((45, 55, 70)),
        "portrait.bw.jpg": _make_jpeg((55, 65, 80)),
    }
    for name, data in photos.items():
        req("POST", f"/api/projects/{pid}/photos", data, {"X-Filename": name})
    req("POST", f"/api/projects/{pid}/analyze")
    assert wait_job(pid, "analyze")["state"] == "done"

    for name, data in photos.items():
        code, _, _ = req(
            "POST",
            f"/api/projects/{pid}/references",
            _warm_edit(data),
            {"X-Photo-Name": name, "X-Filename": f"{name}.edit.jpg"},
        )
        assert code == 200

    code, _, _ = req("DELETE", f"/api/projects/{pid}/references/portrait.jpg")
    assert code == 200
    code, state, _ = req("GET", f"/api/projects/{pid}")
    assert code == 200
    assert "portrait.jpg" not in state["references"]
    assert "portrait.bw.jpg" in state["references"]


def test_unsupported_extension_checked_before_empty_body(api_server):
    req, _, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]

    code, res, _ = req("POST", f"/api/projects/{pid}/photos", b"", {"X-Filename": "clip.MOV"})
    assert code == 422
    assert res["ok"] is False
    assert "unsupported file format (.mov)" in res["error"]


def test_concurrent_photo_imports_and_chunked_upload(api_server, tmp_path):
    import http.client
    from concurrent.futures import ThreadPoolExecutor

    req, _, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    samples = [_make_jpeg((40 + i * 10, 60 + i * 5, 80)) for i in range(6)]

    def upload_one(idx: int):
        return req("POST", f"/api/projects/{pid}/photos", samples[idx], {"X-Filename": f"shot_{idx}.jpg"})

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(upload_one, range(len(samples))))
    assert all(code == 200 and body["ok"] for code, body, _ in results)

    _, state, _ = req("GET", f"/api/projects/{pid}")
    assert len(state["imported"]) == len(samples)

    # Chunked transfer-encoding upload on a standalone server
    srv = react_studio.make_server(tmp_path / "chunked-data", "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        host, port = srv.server_address
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("POST", "/api/projects")
        proj2 = json.loads(conn.getresponse().read())
        payload = _make_jpeg((110, 120, 130))
        conn.putrequest("POST", f"/api/projects/{proj2['id']}/photos")
        conn.putheader("Host", f"{host}:{port}")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.putheader("X-Filename", "chunked.jpg")
        conn.endheaders()
        mid = len(payload) // 2
        for chunk in (payload[:mid], payload[mid:]):
            conn.send(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        conn.send(b"0\r\n\r\n")
        resp = conn.getresponse()
        body = json.loads(resp.read())
        conn.close()
        assert resp.status == 200 and body["ok"] is True and body["photo"]["name"] == "chunked.jpg"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)


def test_load_preview_icc_downscales_fast_and_converts(tmp_path):
    import imagecodecs
    from morph.imageio import load_preview, load_rgb

    src = tmp_path / "adobergb.jpg"
    arr = np.full((600, 800, 3), (220, 60, 40), dtype=np.uint8)
    Image.fromarray(arr).save(src, quality=98, icc_profile=imagecodecs.cms_profile("adobergb"))

    prev = load_preview(src, 200)
    ref = load_rgb(src, 200)
    assert prev.shape == (150, 200, 3)
    assert prev.dtype == np.float32
    np.testing.assert_allclose(prev.mean(axis=(0, 1)), ref.mean(axis=(0, 1)), atol=0.02)


def test_retried_upload_with_same_id_does_not_duplicate(api_server):
    req, _, _ = api_server
    _, project, _ = req("POST", "/api/projects")
    pid = project["id"]
    payload = _make_jpeg((90, 100, 110))
    headers = {"X-Filename": "DSC_001.jpg", "X-Upload-Id": "retry-key-123"}

    c1, r1, _ = req("POST", f"/api/projects/{pid}/photos", payload, headers)
    c2, r2, _ = req("POST", f"/api/projects/{pid}/photos", payload, headers)
    assert c1 == 200 and c2 == 200
    assert r1 == r2

    _, state, _ = req("GET", f"/api/projects/{pid}")
    assert len(state["imported"]) == 1


def test_truncated_upload_is_ignored_so_retry_succeeds(tmp_path):
    import socket

    srv = react_studio.make_server(tmp_path / "trunc-data", "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        host, port = srv.server_address
        import http.client

        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("POST", "/api/projects")
        pid = json.loads(conn.getresponse().read())["id"]
        conn.close()

        payload = _make_jpeg((90, 100, 110))
        # Send truncated body (claims full Content-Length, closes after half)
        with socket.create_connection((host, port), timeout=5) as sock:
            raw_req = (
                f"POST /api/projects/{pid}/photos HTTP/1.0\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"X-Filename: retry.jpg\r\n"
                f"X-Upload-Id: trunc-key-1\r\n\r\n"
            ).encode() + payload[: len(payload) // 2]
            sock.sendall(raw_req)
        time.sleep(0.1)

        # Retry with the same X-Upload-Id and complete body should import cleanly
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request(
            "POST",
            f"/api/projects/{pid}/photos",
            body=payload,
            headers={"X-Filename": "retry.jpg", "X-Upload-Id": "trunc-key-1"},
        )
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 200 and body["ok"] is True and body["photo"]["name"] == "retry.jpg"
        conn.request("GET", f"/api/projects/{pid}")
        state = json.loads(conn.getresponse().read())
        conn.close()
        assert len(state["imported"]) == 1
        assert state["unreadable"] == []
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)



