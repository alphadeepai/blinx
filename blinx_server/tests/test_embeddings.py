import os
os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from blinx_server.config import ServerConfig
from blinx_server.handlers.embeddings import EmbeddingGemma2Handler, _format_embedding_inputs
from blinx_server.handlers.registry import get_handler
from blinx_server.app import create_app


def test_registry_routes_embeddinggemma2():
    cfg_by_model = ServerConfig(model_id="google/embeddinggemma-2", task_type="text", load_weights=False)
    assert isinstance(get_handler(cfg_by_model), EmbeddingGemma2Handler)

    cfg_by_task = ServerConfig(model_id="custom/model", task_type="embeddings", load_weights=False)
    assert isinstance(get_handler(cfg_by_task), EmbeddingGemma2Handler)


def test_prefix_formatting():
    texts, pname = _format_embedding_inputs(["hello"], input_type="query")
    assert texts == ["hello"]
    assert pname == "SearchQuery"

    texts_doc, pname_doc = _format_embedding_inputs(["body"], input_type="document", titles=["manual.pdf"])
    assert texts_doc == ["title: manual.pdf | text: body"]
    assert pname_doc is None


def test_v1_embeddings_endpoint_and_matryoshka():
    cfg = ServerConfig(
        model_id="google/embeddinggemma-2",
        task_type="embeddings",
        load_weights=False,
        load_dtype="float32",
        database_url=None,
        auth_token="test-secret-token",
    )
    handler = get_handler(cfg)
    app = create_app(handler=handler, config=cfg)

    with TestClient(app) as client:
        # Auth enforced
        unauth = client.post("/v1/embeddings", json={"input": "hello"})
        assert unauth.status_code == 401

        headers = {"Authorization": "Bearer test-secret-token"}

        # Default 768-dim L2-normalized batch
        resp = client.post(
            "/v1/embeddings",
            headers=headers,
            json={
                "model": "google/embeddinggemma-2",
                "input": ["fishing reel maintenance", "chocolate cake recipe"],
                "input_type": "document",
                "titles": ["manual.pdf", "cookbook.pdf"],
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["object"] == "list"
        assert len(body["data"]) == 2
        v0 = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
        v1 = np.asarray(body["data"][1]["embedding"], dtype=np.float32)
        assert v0.shape == (768,)
        assert v1.shape == (768,)
        assert np.isclose(np.linalg.norm(v0), 1.0, atol=1e-3)
        assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-3)
        assert body["usage"]["prompt_tokens"] > 0

        # Matryoshka 256-dim truncation
        resp_256 = client.post(
            "/v1/embeddings",
            headers=headers,
            json={
                "input": "how to clean a spinning reel",
                "input_type": "query",
                "dimensions": 256,
            },
        )
        assert resp_256.status_code == 200, resp_256.text
        v_q = np.asarray(resp_256.json()["data"][0]["embedding"], dtype=np.float32)
        assert v_q.shape == (256,)
        assert np.isclose(np.linalg.norm(v_q), 1.0, atol=1e-3)
