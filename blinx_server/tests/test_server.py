from __future__ import annotations

import asyncio
import json
import os
import tempfile
import numpy as np
import pytest
import pytest_asyncio
import httpx
import safetensors.numpy

# Ensure KERAS_BACKEND=jax
os.environ.setdefault("KERAS_BACKEND", "jax")

from blinx import LoraConfig, LoraRule
from blinx_keras import save_lora_adapter
from blinx_server.config import ServerConfig
from blinx_server.batcher import Sample
from blinx_server.handlers.registry import get_handler
from blinx_server.handlers.text import GenericTextHandler, Gemma3TextHandler, Gemma4TextHandler
from blinx_server.handlers.vision import GenericVisionHandler
from blinx_server.handlers.multimodal import GenericMultimodalHandler
from blinx_server.handlers.audio import GenericAudioHandler
from blinx_server.lora_manager import LoraManager
from blinx_server.vllm_exporter import export_lora_for_vllm
from blinx_server.app import create_app
from blinx_server.evaluation import run_evaluation


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest_asyncio.fixture
async def server_setup(temp_dir):
    config = ServerConfig(
        load_weights=False,
        local_storage_dir=temp_dir,
        gcs_mount_path=temp_dir,
        inference_batch_size=4,
        max_queue_time=0.05,
        max_new_tokens=8,
        auth_token="test-secret-token",
    )
    lora_mgr = LoraManager()
    handler = GenericTextHandler(config)
    app = create_app(handler=handler, config=config, lora_mgr=lora_mgr)
    try:
        yield app, config, handler, lora_mgr
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_server_health_and_mcp_auth(server_setup):
    """Verifies /health probe and Bearer token enforcement on /mcp HTTP transport."""
    app, config, handler, lora_mgr = server_setup
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health check is public
        res = await client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["mcp"] is True
        assert "zero_adapter" in data["adapters"]

        # 2. Accessing /mcp without auth token
        res_no_auth = await client.get("/mcp")
        assert res_no_auth.status_code in (401, 404, 405) # 401 unauthorized or method rejected

        # 3. Accessing /mcp with bad auth token
        bad_headers = {"Authorization": "Bearer bad_token_123"}
        res_bad = await client.get("/mcp", headers=bad_headers)
        assert res_bad.status_code == 403


@pytest.mark.asyncio
async def test_mcp_tool_discovery_and_health(server_setup):
    """Verifies that all FastMCP tools are registered and callable."""
    app, config, handler, lora_mgr = server_setup
    mcp = getattr(app.state, "mcp_server", None)
    assert mcp is not None

    tools = await mcp.list_tools()
    tool_names = [t.name for t in tools]

    expected = [
        "get_health",
        "get_server_config",
        "generate_text",
        "run_inference",
        "evaluate_model",
        "finetune_model",
        "deploy_adapter",
        "list_adapters",
        "export_to_vllm",
    ]
    for exp in expected:
        assert exp in tool_names, f"Missing MCP tool: {exp}"

    # Test get_health tool
    health_res = await mcp.call_tool("get_health", {})
    assert not health_res.is_error
    health_data = json.loads(health_res.content[0].text)
    assert health_data["status"] == "ok"
    assert "zero_adapter" in health_data["adapters"]

    # Test get_server_config tool
    cfg_res = await mcp.call_tool("get_server_config", {})
    assert not cfg_res.is_error
    cfg_data = json.loads(cfg_res.content[0].text)
    assert cfg_data["inference_batch_size"] == 4


@pytest.mark.asyncio
async def test_mcp_concurrent_multi_adapter_batching(server_setup):
    """Tests concurrent calls with different adapters through FastMCP tools."""
    app, config, handler, lora_mgr = server_setup
    mcp = app.state.mcp_server

    # Register 2 distinct custom adapters in LoraManager
    base_ad = handler.init_zero_adapter(seed=42)
    ad_a = {
        k: {
            "a": np.random.randn(*v["a"].shape).astype(np.float32),
            "b": np.random.randn(*v["b"].shape).astype(np.float32),
        }
        for k, v in base_ad.items()
    }
    ad_b = {
        k: {
            "a": np.random.randn(*v["a"].shape).astype(np.float32) * 4.0,
            "b": np.random.randn(*v["b"].shape).astype(np.float32) * 4.0,
        }
        for k, v in base_ad.items()
    }

    lora_mgr.register_adapter("adapter_a", {"params": ad_a, "config": handler.lora_config})
    lora_mgr.register_adapter("adapter_b", {"params": ad_b, "config": handler.lora_config})

    # Call generate_text concurrently via FastMCP
    call_a = mcp.call_tool("generate_text", {"prompt": "Prompt A", "lora_name": "adapter_a"})
    call_b = mcp.call_tool("generate_text", {"prompt": "Prompt B", "lora_name": "adapter_b"})
    call_z = mcp.call_tool("generate_text", {"prompt": "Prompt Zero", "lora_name": "zero_adapter"})

    res_a, res_b, res_z = await asyncio.gather(call_a, call_b, call_z)

    assert not res_a.is_error
    assert not res_b.is_error
    assert not res_z.is_error

    text_a = res_a.content[0].text
    text_b = res_b.content[0].text
    assert text_a != text_b


@pytest.mark.asyncio
async def test_mcp_adapter_deployment_and_serving(server_setup, temp_dir):
    """Tests deploying an adapter from disk and using it via MCP."""
    app, config, handler, lora_mgr = server_setup
    mcp = app.state.mcp_server

    session_id = "sess_mcp_dep"
    lora_name = "deployed_adapter_mcp"
    adapter_dir = os.path.join(temp_dir, f"source=user/session={session_id}/adapters/name={lora_name}")

    base_ad = handler.init_zero_adapter(seed=123)
    ad_weights = {
        k: {
            "a": np.random.randn(*v["a"].shape).astype(np.float32),
            "b": np.random.randn(*v["b"].shape).astype(np.float32),
        }
        for k, v in base_ad.items()
    }
    save_lora_adapter(adapter_dir, ad_weights, handler.lora_config)

    # 1. Deploy via MCP (registers tenant-scoped session__loraName key)
    dep_res = await mcp.call_tool("deploy_adapter", {"session_id": session_id, "lora_name": lora_name})
    assert not dep_res.is_error
    data = json.loads(dep_res.content[0].text)
    assert data["status"] == "success"
    expected_key = f"{session_id}__{lora_name}"
    assert data["adapter_key"] == expected_key

    # 2. Check list_adapters
    list_res = await mcp.call_tool("list_adapters", {})
    adapters_list = json.loads(list_res.content[0].text)
    assert expected_key in adapters_list

    # 3. Generate text with deployed adapter via session_id + lora_name
    gen_res = await mcp.call_tool("generate_text", {"prompt": "Testing deployed adapter", "lora_name": lora_name, "session_id": session_id})
    assert not gen_res.is_error


@pytest.mark.asyncio
async def test_mcp_finetune_flow(server_setup):
    """Tests fine-tuning through MCP tool."""
    app, config, handler, lora_mgr = server_setup
    mcp = app.state.mcp_server

    ft_payload = {
        "session_id": "test_mcp_ft",
        "lora_name": "finetuned_mcp_ad",
        "epochs": 2,
        "lr": 0.005,
        "export_vllm": True,
        "train_data": [
            {"prompt": "Test input 1", "response": "Response 1"},
            {"prompt": "Test input 2", "response": "Response 2"},
        ],
    }
    res = await mcp.call_tool("finetune_model", ft_payload)
    assert not res.is_error
    data = json.loads(res.content[0].text)
    assert data["status"] == "completed"
    assert len(data["losses"]) == 2
    assert os.path.exists(data["adapter_path"])
    assert "vllm_adapter_path" in data


@pytest.mark.asyncio
async def test_mcp_evaluation_flow(server_setup, temp_dir):
    """Tests evaluate_model MCP tool against ground-truth sidecars."""
    app, config, handler, lora_mgr = server_setup
    mcp = app.state.mcp_server

    session_id = "eval_session_1"
    sess_dir = os.path.join(temp_dir, f"source=user/session={session_id}")
    os.makedirs(sess_dir, exist_ok=True)

    # Create dummy images and sidecar annotations
    img1 = os.path.join(sess_dir, "img1.png")
    img2 = os.path.join(sess_dir, "img2.png")
    open(img1, "w").write("dummy")
    open(img2, "w").write("dummy")

    sidecar1 = os.path.join(sess_dir, "img1.png.user_annotations.captioning.json")
    sidecar2 = os.path.join(sess_dir, "img2.png.user_annotations.captioning.json")
    with open(sidecar1, "w") as f:
        json.dump({"caption": "a red car on the road"}, f)
    with open(sidecar2, "w") as f:
        json.dump({"caption": "a blue bicycle in the park"}, f)

    # Write holdout.json
    holdout_file = os.path.join(sess_dir, "holdout.json")
    with open(holdout_file, "w") as f:
        json.dump({"holdoutPaths": [img1]}, f)

    # 1. Evaluate on holdout set
    eval_res = await mcp.call_tool(
        "evaluate_model",
        {
            "session_id": session_id,
            "lora_name": "zero_adapter",
            "task_type": "captioning",
            "target_set": "holdout",
        },
    )
    assert not eval_res.is_error
    eval_data = json.loads(eval_res.content[0].text)
    assert eval_data["status"] == "completed"
    assert eval_data["evaluatedCount"] == 1
    assert "primaryMetric" in eval_data
    assert "metrics" in eval_data

    # 2. Evaluate on all set
    eval_all = await mcp.call_tool(
        "evaluate_model",
        {
            "session_id": session_id,
            "lora_name": "zero_adapter",
            "task_type": "captioning",
            "target_set": "all",
        },
    )
    assert not eval_all.is_error
    eval_all_data = json.loads(eval_all.content[0].text)
    assert eval_all_data["evaluatedCount"] == 2


@pytest.mark.asyncio
async def test_llm_export_lora_as_safetensors_vllm(temp_dir):
    """Directly tests exporting LoRA adapter to vLLM-compatible PEFT safetensors format."""
    src_dir = os.path.join(temp_dir, "adapter_src")
    vllm_dir = os.path.join(temp_dir, "adapter_vllm")

    cfg = LoraConfig(
        model_name="google/gemma-3-1b-it",
        lora_rank=4,
        alpha=16.0,
        rules=[LoraRule(pattern=".*attention/output_proj.*", in_posn=[0], out_posn=[1], scan_posn=None)],
    )

    in_dim, out_dim, r = 32, 64, 4
    params = {
        "decoder_layer_0/attention/output_proj": {
            "a": np.random.randn(in_dim, r).astype(np.float32),
            "b": np.random.randn(r, out_dim).astype(np.float32),
        }
    }
    save_lora_adapter(src_dir, params, cfg)

    # Export to vLLM format
    out_dir = export_lora_for_vllm(src_dir, target_dir=vllm_dir, base_model_id="google/gemma-3-1b-it")
    assert out_dir == vllm_dir

    config_file = os.path.join(vllm_dir, "adapter_config.json")
    weights_file = os.path.join(vllm_dir, "adapter_model.safetensors")
    assert os.path.exists(config_file)
    assert os.path.exists(weights_file)

    with open(config_file) as f:
        peft_config = json.load(f)
    assert peft_config["peft_type"] == "LORA"
    assert peft_config["r"] == 4
    assert "o_proj" in peft_config["target_modules"]

    loaded_st = safetensors.numpy.load_file(weights_file)
    key_a = "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"
    key_b = "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight"
    assert key_a in loaded_st
    assert key_b in loaded_st


@pytest.mark.asyncio
async def test_mcp_export_to_vllm_tool(server_setup, temp_dir):
    """Tests the export_to_vllm MCP tool."""
    app, config, handler, lora_mgr = server_setup
    mcp = app.state.mcp_server

    session_id = "vllm_mcp_sess"
    lora_name = "test_llm_mcp_ad"
    adapter_dir = os.path.join(temp_dir, f"source=user/session={session_id}/adapters/name={lora_name}")

    base_ad = handler.init_zero_adapter(seed=99)
    save_lora_adapter(adapter_dir, base_ad, handler.lora_config)

    res = await mcp.call_tool("export_to_vllm", {"session_id": session_id, "lora_name": lora_name})
    assert not res.is_error
    data = json.loads(res.content[0].text)
    assert data["status"] == "success"
    assert "vllm_adapter_path" in data
    assert os.path.exists(os.path.join(data["vllm_adapter_path"], "adapter_model.safetensors"))


@pytest.mark.asyncio
async def test_generic_handler_gemma3_mcp(temp_dir):
    """Tests Gemma3TextHandler via FastMCP generate_text tool."""
    import keras
    keras.utils.set_random_seed(42)
    config = ServerConfig(
        load_weights=False,
        local_storage_dir=temp_dir,
        task_type="text",
        model_id="google/gemma-3-1b-it",
        max_new_tokens=8,
    )
    handler = Gemma3TextHandler(config)
    app = create_app(handler=handler, config=config)
    try:
        mcp = app.state.mcp_server
        res = await mcp.call_tool("generate_text", {"prompt": "Gemma 3 hello!"})
        assert not res.is_error
        assert len(res.content[0].text) > 0
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_generic_handler_llama_mcp(temp_dir):
    """Tests GenericTextHandler (LLaMA) via FastMCP generate_text tool."""
    config = ServerConfig(
        load_weights=False,
        local_storage_dir=temp_dir,
        task_type="text",
        model_id="meta-llama/Llama-3.2-1B",
        max_new_tokens=8,
    )
    handler = GenericTextHandler(config)
    app = create_app(handler=handler, config=config)
    try:
        mcp = app.state.mcp_server
        res = await mcp.call_tool("generate_text", {"prompt": "LLaMA 3 hello!"})
        assert not res.is_error
        assert len(res.content[0].text) > 0
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_generic_handler_vision_detr_mcp(temp_dir):
    """Tests GenericVisionHandler (DETR) via FastMCP run_inference tool."""
    config = ServerConfig(load_weights=False, local_storage_dir=temp_dir, task_type="vision", model_id="facebook/detr-resnet-50")
    handler = GenericVisionHandler(config)
    app = create_app(handler=handler, config=config)
    try:
        mcp = app.state.mcp_server
        res = await mcp.call_tool("run_inference", {"data": "test_image.jpg", "classes": ["car", "bus"]})
        assert not res.is_error
        data = json.loads(res.content[0].text)
        assert "objects" in data
        assert len(data["objects"]) > 0
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_generic_handler_multimodal_clip_mcp(temp_dir):
    """Tests GenericMultimodalHandler (CLIP) via FastMCP run_inference tool."""
    config = ServerConfig(load_weights=False, local_storage_dir=temp_dir, task_type="multimodal", model_id="openai/clip-vit-base-patch32")
    handler = GenericMultimodalHandler(config)
    app = create_app(handler=handler, config=config)
    try:
        mcp = app.state.mcp_server
        res = await mcp.call_tool("run_inference", {"data": "test_prompt_with_image"})
        assert not res.is_error
        data = json.loads(res.content[0].text)
        assert "text" in data
        assert data["task_type"] == "multimodal"
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_generic_handler_audio_whisper_mcp(temp_dir):
    """Tests GenericAudioHandler (Whisper) via FastMCP run_inference tool."""
    config = ServerConfig(load_weights=False, local_storage_dir=temp_dir, task_type="audio", model_id="openai/whisper-tiny")
    handler = GenericAudioHandler(config)
    app = create_app(handler=handler, config=config)
    try:
        mcp = app.state.mcp_server
        res = await mcp.call_tool("run_inference", {"data": "test_audio.wav"})
        assert not res.is_error
        data = json.loads(res.content[0].text)
        assert "transcript" in data
        assert data["task_type"] == "audio"
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_v1_completions_and_unknown_adapter_404(server_setup):
    """Tests POST /v1/completions 200 response and 404 for unknown adapter without failing co-batched requests."""
    app, config, handler, lora_mgr = server_setup
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {config.auth_token}"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        req_ok = client.post(
            "/v1/completions",
            headers=headers,
            json={"model": "zero_adapter", "prompt": "Hello world", "max_tokens": 4, "ignore_eos": True},
        )
        req_missing = client.post(
            "/v1/completions",
            headers=headers,
            json={"model": "nonexistent_adapter", "prompt": "Should 404", "max_tokens": 4, "ignore_eos": True},
        )
        res_ok, res_missing = await asyncio.gather(req_ok, req_missing)

        assert res_ok.status_code == 200
        body = res_ok.json()
        assert body["model"] == "zero_adapter"
        assert len(body["choices"]) == 1
        assert isinstance(body["choices"][0]["text"], str)
        assert body["usage"]["prompt_tokens"] > 0
        assert body["usage"]["completion_tokens"] > 0

        assert res_missing.status_code == 404


def test_run_inference_batch_mixed_max_tokens_and_ignore_eos_check(temp_dir):
    """Verifies mixed max_new_tokens slices per sample while mixed ignore_eos raises ValueError."""
    from blinx_server.batcher import Sample

    config = ServerConfig(load_weights=False, local_storage_dir=temp_dir)
    handler = GenericTextHandler(config)
    handler.load_model()
    handler.enable_lora()

    s1 = Sample(data="Hello", task_type="text", extra={"max_new_tokens": 4, "ignore_eos": True})
    s2 = Sample(data="World", task_type="text", extra={"max_new_tokens": 8, "ignore_eos": True})
    res = handler.run_inference_batch([s1, s2])
    assert len(res) == 2
    assert res[0]["completion_tokens"] <= 4
    assert res[1]["completion_tokens"] <= 8

    s3 = Sample(data="Mix", task_type="text", extra={"max_new_tokens": 4, "ignore_eos": False})
    with pytest.raises(ValueError, match="ignore_eos"):
        handler.run_inference_batch([s1, s3])


@pytest.mark.asyncio
async def test_heterogeneous_ranks_bfloat16_and_lru_eviction(temp_dir):
    """Tests max_rank=32, bfloat16 zero_adapter, zero_adapter slot exclusion, LRU eviction, and /health counters."""
    import ml_dtypes

    config = ServerConfig(
        load_weights=False,
        load_dtype="bfloat16",
        local_storage_dir=temp_dir,
        max_loaded_adapters=2,
        max_lora_rank=32,
        inference_batch_size=1,
        max_new_tokens=4,
    )
    lora_mgr = LoraManager()
    handler = Gemma3TextHandler(config)
    app = create_app(handler=handler, config=config, lora_mgr=lora_mgr)
    try:
        zero_entry = lora_mgr.get_adapter("zero_adapter")
        first_layer = next(iter(zero_entry["params"].values()))
        assert first_layer["a"].dtype == ml_dtypes.bfloat16

        # Register 3 user adapters with ranks 8, 16, 32 (exceeds max_loaded_adapters=2)
        for name, rank in [("ad_r8", 8), ("ad_r16", 16), ("ad_r32", 32)]:
            cfg = LoraConfig(
                model_name="gemma3_1b_it",
                lora_rank=rank,
                alpha=float(2 * rank),
                rules=handler.lora_config.rules,
            )
            params = {
                k: {
                    "a": np.random.randn(v["a"].shape[0], rank).astype(ml_dtypes.bfloat16),
                    "b": np.random.randn(rank, v["b"].shape[1]).astype(ml_dtypes.bfloat16),
                }
                for k, v in zero_entry["params"].items()
            }
            lora_mgr.register_adapter(name, {"params": params, "config": cfg})

        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {config.auth_token}"}
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Load ad_r8 (miss), ad_r16 (miss) -> 2 user slots occupied + zero_adapter
            assert (await client.post("/v1/completions", headers=headers, json={"model": "ad_r8", "prompt": "p1", "max_tokens": 2})).status_code == 200
            assert (await client.post("/v1/completions", headers=headers, json={"model": "ad_r16", "prompt": "p2", "max_tokens": 2})).status_code == 200
            # 2. Touch ad_r8 again (hit) so ad_r16 becomes LRU
            assert (await client.post("/v1/completions", headers=headers, json={"model": "ad_r8", "prompt": "p3", "max_tokens": 2})).status_code == 200
            # 3. Load ad_r32 (miss) -> evicts ad_r16, keeps ad_r8 and zero_adapter
            assert (await client.post("/v1/completions", headers=headers, json={"model": "ad_r32", "prompt": "p4", "max_tokens": 2})).status_code == 200

            assert "zero_adapter" in app.state.lora_pool
            assert "ad_r8" in app.state.lora_pool
            assert "ad_r32" in app.state.lora_pool
            assert "ad_r16" not in app.state.lora_pool

            health = (await client.get("/health")).json()
            assert health["load_dtype"] == "bfloat16"
            assert health["max_loaded_adapters"] == 2
            assert health["max_lora_rank"] == 32
            assert health["hits"] == 1
            assert health["misses"] == 3
            assert health["evictions"] == 1
            assert health["active_slots"] == 2
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_adapters_dir_startup_loading(temp_dir):
    """Tests that adapters_dir pre-registers all adapter subdirectories at startup."""
    adapters_dir = os.path.join(temp_dir, "adapters")
    os.makedirs(adapters_dir, exist_ok=True)

    cfg = ServerConfig(load_weights=False, local_storage_dir=temp_dir)
    tmp_handler = Gemma3TextHandler(cfg)
    tmp_handler.load_model()
    tmp_handler.enable_lora()
    base_ad = tmp_handler.init_zero_adapter(seed=1)

    for idx in range(3):
        save_lora_adapter(os.path.join(adapters_dir, f"lora_{idx}"), base_ad, tmp_handler.lora_config)

    startup_cfg = ServerConfig(
        load_weights=False,
        local_storage_dir=temp_dir,
        adapters_dir=adapters_dir,
        max_loaded_adapters=4,
    )
    lora_mgr = LoraManager()
    app = create_app(handler=Gemma3TextHandler(startup_cfg), config=startup_cfg, lora_mgr=lora_mgr)
    try:
        registered = lora_mgr.list_adapters()
        for idx in range(3):
            assert f"lora_{idx}" in registered
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


def test_load_weights_true_propagates_error(temp_dir):
    """Verifies load_weights=True does not silently fall back to dummy model on failure."""
    cfg = ServerConfig(
        load_weights=True,
        model_id="nonexistent/invalid-model-id-xyz-12345",
        local_storage_dir=temp_dir,
    )
    with pytest.raises(Exception):
        GenericTextHandler(cfg).load_model()
    with pytest.raises(Exception):
        Gemma3TextHandler(cfg).load_model()


def test_registry_honors_explicit_audio_over_gemma_name():
    """Ensures future audio/vision Gemma checkpoints are not hijacked by text routing."""
    audio_cfg = ServerConfig(load_weights=False, task_type="audio", model_id="google/gemma-4-E2B-it")
    assert isinstance(get_handler(audio_cfg), GenericAudioHandler)

    text_cfg = ServerConfig(load_weights=False, task_type="text-sft", model_id="google/gemma-4-E2B-it")
    assert isinstance(get_handler(text_cfg), Gemma4TextHandler)
    assert text_cfg.resolved_worker_pool() == "text"
    assert audio_cfg.resolved_worker_pool() == "audio"


@pytest.mark.asyncio
async def test_gemma4_text_sft_finetune_isolation_and_eval(temp_dir):
    """Tests Gemma 4 template formatting, loss masking, finetune->batched cleanup, and text-sft eval."""
    cfg = ServerConfig(
        load_weights=False,
        local_storage_dir=temp_dir,
        gcs_mount_path=temp_dir,
        task_type="text-sft",
        model_id="google/gemma-4-E2B-it",
        inference_batch_size=4,
        max_new_tokens=8,
    )
    lora_mgr = LoraManager()
    handler = Gemma4TextHandler(cfg)
    app = create_app(handler=handler, config=cfg, lora_mgr=lora_mgr)
    try:
        # 1. Verify non-thinking Gemma 4 prompt formatting
        formatted = handler.format_messages(
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Bye"},
            ],
            add_generation_prompt=True,
        )
        assert "<|turn>system\nBe brief.<turn|>" in formatted
        assert "<|turn>model\nHello<turn|>" in formatted
        assert formatted.endswith("<|turn>model\n")

        # 2. Verify assistant-only loss mask zeros out prompt positions
        encoded = handler.encode_sft_conversation(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "OK"},
            ],
            max_seq_len=128,
        )
        assert encoded is not None
        ids, lp = encoded
        assert lp[1] == 0.0
        assert any(v == 1.0 for v in lp)

        # 3. Write session text_dataset.jsonl, annotations override, and holdout.json
        session_id = "sess_text_1"
        sess_dir = os.path.join(temp_dir, f"source=user/session={session_id}")
        os.makedirs(sess_dir, exist_ok=True)
        rows = [
            {"row_id": "row_001", "messages": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}]},
            {"row_id": "row_002", "messages": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}]},
            {"row_id": "row_003", "messages": [{"role": "user", "content": "Q3"}, {"role": "assistant", "content": "OLD"}]},
        ]
        with open(os.path.join(sess_dir, "text_dataset.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(sess_dir, "text_user_annotations.jsonl"), "w") as f:
            f.write(json.dumps({"row_id": "row_003", "messages": [{"role": "user", "content": "Q3"}, {"role": "assistant", "content": "A3"}]}) + "\n")
        with open(os.path.join(sess_dir, "holdout.json"), "w") as f:
            json.dump({"holdoutRowIds": ["row_003"]}, f)

        # Capture baseline zero_adapter output before training
        base_out_before = handler.run_inference_batch([Sample(data={"messages": [{"role": "user", "content": "Q1"}]}, lora_name="zero_adapter")])

        # 4. Run finetune via FinetuneBatcher (train set = row_001, row_002; holdout = row_003)
        ft_res = await app.state.finetune_batcher.process({
            "session_id": session_id,
            "lora_name": "ft_v1",
            "epochs": 1,
            "lr": 2e-4,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "export_vllm": False,
        })
        if isinstance(ft_res, list):
            ft_res = ft_res[0]
        assert ft_res["status"] == "completed"
        assert ft_res["adapter_key"] == f"{session_id}__ft_v1"
        assert lora_mgr.adapter_exists(f"{session_id}__ft_v1")
        assert os.path.exists(os.path.join(ft_res["adapter_path"], "adapter_meta.json"))
        assert ft_res["val_loss"] is not None

        # Verify native training LoRA was cleanly disabled and did not poison zero_adapter
        base_out_after = handler.run_inference_batch([Sample(data={"messages": [{"role": "user", "content": "Q1"}]}, lora_name="zero_adapter")])
        assert base_out_after[0]["text"] == base_out_before[0]["text"]

        # 5. Evaluate on holdout row_003 using tenant-scoped key
        eval_res = await run_evaluation(
            session_id=session_id,
            lora_name="ft_v1",
            adapter_key=f"{session_id}__ft_v1",
            task_type="text-sft",
            inference_batcher=app.state.inference_batcher,
            config=cfg,
            lora_mgr=lora_mgr,
            target_set="holdout",
        )
        assert eval_res["status"] == "completed"
        assert eval_res["evaluatedCount"] == 1
        assert eval_res["primaryMetric"] == "Token F1"
        assert eval_res["val_loss"] is not None
        assert eval_res["val_loss"] > 0.0
        assert "exactMatch" in eval_res["metrics"]
        assert "bleu4" in eval_res["metrics"]
        assert eval_res["metrics"]["sampleOutputs"][0]["groundTruth"] == "A3"

        # 6. Regression test: a SECOND consecutive fine-tune on the same worker must still update LoRA weights
        ft_res2 = await app.state.finetune_batcher.process({
            "session_id": session_id,
            "lora_name": "ft_v2",
            "epochs": 3,
            "lr": 1e-2,
            "grad_accum_steps": 1,
            "lora_rank": 4,
            "lora_alpha": 8.0,
            "export_vllm": False,
        })
        if isinstance(ft_res2, list):
            ft_res2 = ft_res2[0]
        assert ft_res2["status"] == "completed"
        assert lora_mgr.adapter_exists(f"{session_id}__ft_v2")
        assert ft_res2["losses"][-1] < ft_res2["losses"][0]
        saved_v2 = safetensors.numpy.load_file(os.path.join(ft_res2["adapter_path"], "adapter_model.safetensors"))
        assert max(float(np.abs(v).max()) for k, v in saved_v2.items() if k.endswith("/b")) > 0.0
    finally:
        await app.state.main_batcher.stop(force=True)
        await app.state.inference_batcher.stop(force=True)
        await app.state.finetune_batcher.stop(force=True)


@pytest.mark.asyncio
async def test_db_complete_job_avoids_ambiguous_null_param(monkeypatch):
    """Regression test: complete_job must not reuse $3 in `$3 IS NULL` (asyncpg AmbiguousParameterError)."""
    from blinx_server import db

    queries = []

    class _FakeTx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeConn:
        def transaction(self):
            return _FakeTx()

        async def fetchrow(self, sql, *args):
            queries.append(("fetchrow", sql, args))
            return {"mode": "async", "tool_call_id": "tc_1"}

        async def execute(self, sql, *args):
            queries.append(("execute", sql, args))
            return "UPDATE 1"

    class _AcquireCtx:
        def __init__(self, conn):
            self.conn = conn

        async def __aenter__(self):
            return self.conn

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakePool:
        def __init__(self):
            self.conn = _FakeConn()

        def acquire(self):
            return _AcquireCtx(self.conn)

    fake_pool = _FakePool()

    async def _fake_get_db_pool(db_url=None):
        return fake_pool

    monkeypatch.setattr(db, "get_db_pool", _fake_get_db_pool)

    await db.complete_job(job_id="job_ok", result_data={"evaluatedCount": 4}, error_message=None)
    await db.complete_job(job_id="job_err", result_data=None, error_message="boom")

    fetch_queries = [q for q in queries if q[0] == "fetchrow"]
    assert len(fetch_queries) == 2
    for _, sql, _ in fetch_queries:
        assert "$3 IS NULL" not in sql
        assert "CASE WHEN $1 = 'completed'" in sql
    assert fetch_queries[0][2] == ("completed", '{"evaluatedCount": 4}', None, "job_ok")
    assert fetch_queries[1][2] == ("error", None, "boom", "job_err")
