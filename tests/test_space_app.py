import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("gradio")

from fastapi.testclient import TestClient

import space.app as space_app


@pytest.fixture
def client():
    return TestClient(space_app.app)


@pytest.fixture
def jpeg_bytes():
    y, x = np.mgrid[:48, :64]
    pixels = np.stack(
        (
            (x * 3 + y * 2) % 256,
            (x * 5 + y * 7) % 256,
            (x * 11 + y * 13) % 256,
        ),
        axis=-1,
    ).astype(np.uint8)
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format="JPEG", quality=95)
    return output.getvalue()


@pytest.fixture
def preset():
    return {"global": {"exposure": 0.5}, "local": {}, "meta": {}}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("MORPH_API_KEY", "test-api-key")


def _headers():
    return {"Authorization": "Bearer test-api-key"}


def _image_ref(data: bytes, name: str = "sample.jpg", url: str = "https://files.example/photo"):
    return {"name": name, "id": "image-id", "mime_type": "image/jpeg", "download_link": url}


def test_health_is_open(client, monkeypatch):
    monkeypatch.delenv("MORPH_API_KEY")
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_apply_requires_configured_key(client, monkeypatch):
    monkeypatch.delenv("MORPH_API_KEY")
    response = client.post("/api/apply", json={"openaiFileIdRefs": []})
    assert response.status_code == 503
    assert response.json() == {"error": "api key not configured"}


def test_apply_rejects_wrong_key(client):
    response = client.post(
        "/api/apply",
        headers={"Authorization": "Bearer wrong"},
        json={"openaiFileIdRefs": []},
    )
    assert response.status_code == 401
    assert response.json() == {"error": "invalid api key"}


def test_apply_returns_rendered_jpeg(client, monkeypatch, jpeg_bytes, preset):
    monkeypatch.setattr(space_app, "_download", lambda url: jpeg_bytes)
    response = client.post(
        "/api/apply",
        headers=_headers(),
        json={"openaiFileIdRefs": [_image_ref(jpeg_bytes)], "preset": preset},
    )
    assert response.status_code == 200
    result = response.json()["openaiFileResponse"][0]
    rendered = base64.b64decode(result["content"])
    assert result["name"] == "sample morph.jpg"
    assert result["mime_type"] == "image/jpeg"
    assert rendered.startswith(b"\xff\xd8")
    with Image.open(io.BytesIO(rendered)) as image:
        assert image.size == (64, 48)
        rendered_pixels = np.asarray(image).copy()
    with Image.open(io.BytesIO(jpeg_bytes)) as image:
        original_pixels = np.asarray(image).copy()
    assert np.any(rendered_pixels != original_pixels)
    assert response.json()["applied"][0]["summary"]


def test_apply_uses_attached_json_preset(client, monkeypatch, jpeg_bytes, preset):
    monkeypatch.setattr(
        space_app,
        "_download",
        lambda url: jpeg_bytes if url.endswith("/photo") else json.dumps(preset).encode(),
    )
    response = client.post(
        "/api/apply",
        headers=_headers(),
        json={
            "openaiFileIdRefs": [
                _image_ref(jpeg_bytes),
                {
                    "name": "sample.json",
                    "id": "preset-id",
                    "mime_type": "application/json",
                    "download_link": "https://files.example/preset",
                },
            ]
        },
    )
    assert response.status_code == 200
    assert response.json()["openaiFileResponse"][0]["name"] == "sample morph.jpg"


def test_apply_requires_preset(client, monkeypatch, jpeg_bytes):
    monkeypatch.setattr(space_app, "_download", lambda url: jpeg_bytes)
    response = client.post(
        "/api/apply",
        headers=_headers(),
        json={"openaiFileIdRefs": [_image_ref(jpeg_bytes)]},
    )
    assert response.status_code == 400
    assert response.json() == {"error": "no preset attached. upload a morph preset json too."}


def test_apply_rejects_non_https_links(client, jpeg_bytes, preset):
    response = client.post(
        "/api/apply",
        headers=_headers(),
        json={
            "openaiFileIdRefs": [_image_ref(jpeg_bytes, url="http://files.example/photo")],
            "preset": preset,
        },
    )
    assert response.status_code == 400
    assert response.json() == {"error": "could not download sample.jpg"}


def test_apply_upload_returns_jpeg_attachment(client, jpeg_bytes, preset):
    response = client.post(
        "/api/apply-upload",
        headers=_headers(),
        files={
            "image": ("sample.jpg", jpeg_bytes, "image/jpeg"),
            "preset": ("preset.json", json.dumps(preset).encode(), "application/json"),
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert 'filename="sample morph.jpg"' in response.headers["content-disposition"]
    assert response.content.startswith(b"\xff\xd8")
