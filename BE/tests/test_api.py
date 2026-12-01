from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import main


class Encoder:
    def encode_text(self, query):
        return np.array([1.0, 0.0], dtype=np.float32)

    def encode_image(self, image):
        return np.array([0.0, 1.0], dtype=np.float32)


def test_text_and_image_search(tmp_path, monkeypatch):
    images = tmp_path / "images"
    embeddings = tmp_path / "embeddings"
    images.mkdir()
    embeddings.mkdir()
    (images / "one.png").write_bytes(b"sample")
    np.savez(embeddings / "pe-core.npz", embeddings=np.eye(2, dtype=np.float32), paths=np.array(["one.png", "two.png"]))
    monkeypatch.setattr(main, "IMAGE_ROOT", images)
    monkeypatch.setattr(main, "EMBEDDINGS_ROOT", embeddings)
    monkeypatch.setattr(main, "INDEX_SCOPE", "")
    monkeypatch.setattr(main, "DUPLICATE_THRESHOLD", 1.01)
    monkeypatch.setattr(main, "_indexes", {})
    monkeypatch.setattr(main, "_encoders", {"pe-core": Encoder()})
    client = TestClient(main.app)

    text = client.post("/search/text", json={"query": "tree pose", "top_k": 1})
    assert text.status_code == 200
    assert text.json()["results"][0]["path"] == "one.png"
    assert text.json()["results"][0]["image_url"] == "/images/one.png"
    monkeypatch.setattr(main, "PUBLIC_BASE_URL", "https://api.example.com/asuna")
    remote = client.post("/search/text", json={"query": "tree pose", "top_k": 1})
    assert remote.json()["results"][0]["image_url"] == "https://api.example.com/asuna/images/one.png"
    assert client.get("/images/one.png").content == b"sample"

    file = BytesIO()
    Image.new("RGB", (2, 2)).save(file, format="PNG")
    result = client.post("/search/image", files={"file": ("query.png", file.getvalue(), "image/png")}, data={"top_k": "1"})
    assert result.status_code == 200
    assert result.json()["results"][0]["path"] == "two.png"
    assert client.post("/search/text", json={"query": " ", "model": "pe-core"}).status_code == 422
    assert client.post("/search/text", json={"query": "pose", "model": "dinov2"}).status_code == 422
    assert client.post("/search/image", files={"file": ("bad.png", b"invalid", "image/png")}).status_code == 400


def test_missing_embeddings_returns_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EMBEDDINGS_ROOT", tmp_path)
    monkeypatch.setattr(main, "_indexes", {})
    response = TestClient(main.app).post("/search/text", json={"query": "pose"})
    assert response.status_code == 503


def test_image_search_uses_database_only_and_excludes_query(tmp_path, monkeypatch):
    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    np.savez(embeddings / "pe-core.npz", embeddings=np.array([[0, 1], [0, 1], [0.2, 1], [1, 0]], dtype=np.float32),
             paths=np.array(["query/Q07.jpg", "db/P07_01.jpg", "db/P07_02.jpg", "db/P08_03.jpg"]))
    hist = np.zeros((2, 512), dtype=np.float32)
    hist[0, 0], hist[0, 1], hist[1, 511] = 0.6, 0.4, 1
    np.savez(embeddings / "hsv_hist.npz", embeddings=hist, paths=np.array(["db/black.jpg", "db/white.jpg"]))
    monkeypatch.setattr(main, "EMBEDDINGS_ROOT", embeddings)
    monkeypatch.setattr(main, "INDEX_SCOPE", "db/")
    monkeypatch.setattr(main, "_indexes", {})
    monkeypatch.setattr(main, "_encoders", {"pe-core": Encoder()})
    client = TestClient(main.app)

    file = BytesIO()
    Image.new("RGB", (2, 2)).save(file, format="PNG")
    body = client.post("/search/image", files={"file": ("P07_01.png", file.getvalue(), "image/png")},
                       data={"top_k": "5"}).json()
    paths = [r["path"] for r in body["results"]]
    assert "query/Q07.jpg" not in paths
    assert paths == ["db/P07_02.jpg", "db/P08_03.jpg"]
    assert body["excluded"] == ["db/P07_01.jpg"]

    hist_body = client.post("/search/image", files={"file": ("photo.png", file.getvalue(), "image/png")},
                            data={"model": "hsv-hist", "top_k": "1"}).json()
    assert hist_body["results"][0]["path"] == "db/black.jpg"
    assert abs(hist_body["results"][0]["score"] - 0.6) < 1e-6
    assert "hsv-hist" in client.get("/health").json()["available_indexes"]


def test_image_search_applies_exif_orientation(tmp_path, monkeypatch):
    seen = {}

    class SizeEncoder:
        def encode_image(self, image):
            seen["size"] = image.size
            return np.array([0.0, 1.0], dtype=np.float32)

    embeddings = tmp_path / "embeddings"
    embeddings.mkdir()
    np.savez(embeddings / "pe-core.npz", embeddings=np.eye(2, dtype=np.float32), paths=np.array(["db/a.jpg", "db/b.jpg"]))
    monkeypatch.setattr(main, "EMBEDDINGS_ROOT", embeddings)
    monkeypatch.setattr(main, "INDEX_SCOPE", "db/")
    monkeypatch.setattr(main, "_indexes", {})
    monkeypatch.setattr(main, "_encoders", {"pe-core": SizeEncoder()})
    # Stored 20 wide x 10 tall with Orientation=6 (rotate 90 degrees): displayed 10 wide x 20 tall.
    exif = Image.Exif()
    exif[0x0112] = 6
    file = BytesIO()
    Image.new("RGB", (20, 10)).save(file, format="JPEG", exif=exif.tobytes())
    response = TestClient(main.app).post("/search/image", files={"file": ("phone.jpg", file.getvalue(), "image/jpeg")})
    assert response.status_code == 200
    assert seen["size"] == (10, 20)
