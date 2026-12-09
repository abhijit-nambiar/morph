from __future__ import annotations

import base64
import hmac
import json
import os
import tempfile
import threading
from pathlib import Path
from urllib.parse import quote, urlsplit

import gradio as gr
import requests
import torch
import uvicorn
from fastapi import FastAPI, File, Header, UploadFile
from fastapi.responses import JSONResponse, Response

from morph.imageio import IMAGE_SUFFIXES
from morph.preset import apply_preset
from morph.recipe import Recipe
from morph.segment import Segmenter

torch.set_num_threads(2)

MAX_IMAGES = 10
MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024
app = FastAPI()
_render_lock = threading.Lock()
_segmenter: Segmenter | None = None


class _DownloadTooLarge(Exception):
    pass


def _recipe_from_preset(preset: dict) -> Recipe:
    if not isinstance(preset, dict):
        raise ValueError("that preset is not a morph preset json")
    data = preset.get("recipe", preset)
    if not isinstance(data, dict):
        raise ValueError("that preset is not a morph preset json")
    try:
        return Recipe.from_json(data)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("that preset is not a morph preset json") from exc


def _has_regional_edits(recipe: Recipe) -> bool:
    return any(abs(value) > 1e-4 for values in recipe.local.values() for value in values.values())


def _get_segmenter() -> Segmenter:
    global _segmenter
    if _segmenter is None:
        _segmenter = Segmenter()
    return _segmenter


def apply_bytes(image_name: str, image_bytes: bytes, preset: dict) -> tuple[str, bytes]:
    suffix = Path(image_name).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError(f"unsupported image format: {image_name}")
    recipe = _recipe_from_preset(preset)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / f"input{suffix}"
        output = Path(directory) / "output.jpg"
        source.write_bytes(image_bytes)
        with _render_lock:
            segmenter = _get_segmenter() if _has_regional_edits(recipe) else None
            apply_preset(source, recipe, output, segmenter=segmenter, quality=92)
        return f"{Path(image_name).stem} morph.jpg", output.read_bytes()


def _download(url: str) -> bytes:
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError("https download required")
    with requests.get(url, stream=True, timeout=60, allow_redirects=False) as response:
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise requests.HTTPError("download did not return a successful response")
        content_length = response.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_DOWNLOAD_BYTES:
                    raise _DownloadTooLarge
            except ValueError:
                pass
        chunks = []
        size = 0
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
                raise _DownloadTooLarge
            chunks.append(chunk)
        return b"".join(chunks)


def _auth_error(authorization: str | None) -> JSONResponse | None:
    api_key = os.environ.get("MORPH_API_KEY")
    if not api_key:
        return JSONResponse(status_code=503, content={"error": "api key not configured"})
    if not authorization or not authorization.startswith("Bearer "):
        return JSONResponse(status_code=401, content={"error": "invalid api key"})
    if not hmac.compare_digest(authorization[7:], api_key):
        return JSONResponse(status_code=401, content={"error": "invalid api key"})
    return None


def _error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _image_refs(refs: list) -> tuple[list[dict], dict | None]:
    images = []
    unsupported = None
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        name = str(ref.get("name", ""))
        suffix = Path(name).suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            images.append(ref)
        elif suffix != ".json" and str(ref.get("mime_type", "")).lower().startswith("image/"):
            unsupported = ref
    return images, unsupported


def _preset_from_json(raw: bytes) -> dict:
    try:
        preset = json.loads(raw)
        _recipe_from_preset(preset)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("that preset is not a morph preset json") from exc
    return preset


def _upload_response(name: str, image: bytes) -> Response:
    ascii_name = name.encode("ascii", "ignore").decode("ascii")
    ascii_name = ascii_name.replace("\\", "_").replace('"', "'").replace("\r", "").replace("\n", "")
    ascii_name = ascii_name or "morph.jpg"
    disposition = f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(name, safe="")}'
    return Response(content=image, media_type="image/jpeg", headers={"Content-Disposition": disposition})


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/apply")
def apply_action(body: dict, authorization: str | None = Header(default=None)):
    auth = _auth_error(authorization)
    if auth:
        return auth

    refs = body.get("openaiFileIdRefs")
    refs = refs if isinstance(refs, list) else []
    images, unsupported = _image_refs(refs)
    if not images:
        if unsupported:
            return _error(f"unsupported image format: {unsupported.get('name', '')}", 400)
        return _error("no image attached", 400)
    if len(images) > MAX_IMAGES:
        return _error("too many images (max 10)", 400)

    preset = body.get("preset")
    if preset is None:
        preset_ref = next(
            (
                ref for ref in refs
                if isinstance(ref, dict) and Path(str(ref.get("name", ""))).suffix.lower() == ".json"
            ),
            None,
        )
        if preset_ref is None:
            return _error("no preset attached. upload a morph preset json too.", 400)
        preset_name = str(preset_ref.get("name", ""))
        preset_url = preset_ref.get("download_link")
        try:
            preset = _preset_from_json(_download(preset_url) if isinstance(preset_url, str) else b"")
        except _DownloadTooLarge:
            return _error(f"{preset_name} is too large", 400)
        except Exception:
            return _error(f"could not download {preset_name}", 400)
    try:
        recipe = _recipe_from_preset(preset)
    except ValueError:
        return _error("that preset is not a morph preset json", 400)

    outputs = []
    applied = []
    for ref in images:
        name = str(ref.get("name", ""))
        url = ref.get("download_link")
        if not isinstance(url, str) or urlsplit(url).scheme.lower() != "https" or not urlsplit(url).netloc:
            return _error(f"could not download {name}", 400)
        try:
            image_bytes = _download(url)
        except _DownloadTooLarge:
            return _error(f"{name} is too large", 400)
        except Exception:
            return _error(f"could not download {name}", 400)
        try:
            output_name, output_bytes = apply_bytes(name, image_bytes, preset)
        except ValueError as exc:
            if str(exc).startswith("unsupported image format:"):
                return _error(str(exc), 400)
            return _error(f"could not apply the preset to {name}", 422)
        except Exception:
            return _error(f"could not apply the preset to {name}", 422)
        outputs.append(
            {
                "name": output_name,
                "mime_type": "image/jpeg",
                "content": base64.b64encode(output_bytes).decode("ascii"),
            }
        )
        applied.append({"name": output_name, "summary": recipe.describe(8)})
    return {"openaiFileResponse": outputs, "applied": applied}


@app.post("/api/apply-upload")
async def apply_upload(
    image: UploadFile = File(...),
    preset: UploadFile = File(...),
    authorization: str | None = Header(default=None),
):
    auth = _auth_error(authorization)
    if auth:
        return auth
    image_name = image.filename or "photo"
    try:
        preset_data = _preset_from_json(await preset.read())
        _recipe_from_preset(preset_data)
    except ValueError:
        return _error("that preset is not a morph preset json", 400)
    try:
        output_name, output_bytes = apply_bytes(image_name, await image.read(), preset_data)
    except ValueError as exc:
        if str(exc).startswith("unsupported image format:"):
            return _error(str(exc), 400)
        return _error(f"could not apply the preset to {image_name}", 422)
    except Exception:
        return _error(f"could not apply the preset to {image_name}", 422)
    return _upload_response(output_name, output_bytes)


def _gradio_apply(image_path: str | None, preset_path: str | None):
    if not image_path:
        raise gr.Error("no image attached")
    if not preset_path:
        raise gr.Error("no preset attached. upload a morph preset json too.")
    image_name = Path(image_path).name
    try:
        preset_data = _preset_from_json(Path(preset_path).read_bytes())
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    try:
        output_name, output_bytes = apply_bytes(image_name, Path(image_path).read_bytes(), preset_data)
    except ValueError as exc:
        if str(exc).startswith("unsupported image format:"):
            raise gr.Error(str(exc)) from exc
        raise gr.Error(f"could not apply the preset to {image_name}") from exc
    except Exception as exc:
        raise gr.Error(f"could not apply the preset to {image_name}") from exc
    with tempfile.NamedTemporaryFile(prefix="morph-", suffix=".jpg", delete=False) as output:
        output.write(output_bytes)
    return output.name, output.name


with gr.Blocks(title="morph preset") as demo:
    gr.Markdown(
        "# morph preset\n\n"
        "applies a morph preset exported from morph studio. regional edits (skin, sky, background) "
        "run the segmentation models on cpu, so the first photo can take a minute."
    )
    with gr.Row():
        image_input = gr.Image(type="filepath", label="photo")
        preset_input = gr.File(label="morph preset (.json)", file_types=[".json"])
    apply_button = gr.Button("apply preset")
    with gr.Row():
        edited_output = gr.Image(label="edited")
        download_output = gr.File(label="download")
    apply_button.click(_gradio_apply, inputs=[image_input, preset_input], outputs=[edited_output, download_output])

app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
