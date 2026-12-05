from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional, Set

from blinx_server.config import ServerConfig
from blinx_server.batcher import InferenceBatcher, Sample
from blinx_server.lora_manager import LoraManager, ensure_adapter_loaded
from blinx_server import eval_metrics
from blinx_server.storage import read_session_text


def load_holdout_paths(session_id: str, storage_dirs: List[str]) -> Set[str]:
    """Loads holdout image paths from holdout.json for a session across candidate storage paths."""
    res: Set[str] = set()
    for base in storage_dirs:
        if not base:
            continue
        holdout_file = os.path.join(base, f"source=user/session={session_id}/holdout.json")
        if os.path.exists(holdout_file):
            try:
                with open(holdout_file) as f:
                    data = json.load(f)
                paths = data.get("holdoutPaths") or data.get("holdout_paths") or []
                for p in paths:
                    res.add(p)
                    res.add(os.path.basename(p))
                return res
            except Exception as e:
                print(f"[evaluation] Warning reading {holdout_file}: {e}")
    return res


def load_text_session_dataset(
    session_id: str,
    config: ServerConfig,
    target_set: str = "holdout",
) -> List[Dict[str, Any]]:
    """Loads normalized text_dataset.jsonl merged with text_user_annotations.jsonl and split by holdout.json."""
    raw_ds = read_session_text(session_id, "text_dataset.jsonl", config)
    if not raw_ds:
        raise FileNotFoundError(f"text_dataset.jsonl not found for session '{session_id}'")

    rows_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for line in raw_ds.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rid = str(obj.get("row_id") or f"row_{len(ordered_ids) + 1:06d}")
        obj["row_id"] = rid
        if rid not in rows_by_id:
            ordered_ids.append(rid)
        rows_by_id[rid] = obj

    raw_ann = read_session_text(session_id, "text_user_annotations.jsonl", config)
    if raw_ann:
        for line in raw_ann.splitlines():
            line = line.strip()
            if not line:
                continue
            ann = json.loads(line)
            rid = str(ann.get("row_id") or "")
            if rid and rid in rows_by_id:
                merged = dict(rows_by_id[rid])
                if isinstance(ann.get("messages"), list):
                    merged["messages"] = ann["messages"]
                rows_by_id[rid] = merged

    holdout_ids: Set[str] = set()
    raw_holdout = read_session_text(session_id, "holdout.json", config)
    if raw_holdout:
        try:
            holdout_data = json.loads(raw_holdout)
            for rid in holdout_data.get("holdoutRowIds") or holdout_data.get("holdout_row_ids") or []:
                holdout_ids.add(str(rid))
        except Exception as e:
            print(f"[evaluation] Warning parsing holdout.json for {session_id}: {e}")

    labeled_rows: List[Dict[str, Any]] = []
    for rid in ordered_ids:
        row = rows_by_id[rid]
        msgs = row.get("messages") or []
        if not msgs or msgs[-1].get("role") != "assistant":
            continue
        target_text = str(msgs[-1].get("content") or "").strip()
        if not target_text:
            continue
        if target_set == "holdout" and holdout_ids and rid not in holdout_ids:
            continue
        if target_set == "train" and holdout_ids and rid in holdout_ids:
            continue
        labeled_rows.append(row)

    return labeled_rows


async def _run_text_sft_evaluation(
    session_id: str,
    lora_name: str,
    effective_adapter_key: str,
    inference_batcher: InferenceBatcher,
    config: ServerConfig,
    target_set: str = "holdout",
    progress_callback=None,
) -> Dict[str, Any]:
    rows = load_text_session_dataset(session_id, config=config, target_set=target_set)
    if not rows:
        raise ValueError(
            f"No labeled text rows found for evaluation in session '{session_id}' (target_set={target_set})"
        )

    if progress_callback:
        progress_callback(20)

    total_items = len(rows)
    completed = 0

    async def eval_row(row: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal completed
        msgs = row["messages"]
        prompt_msgs = msgs[:-1]
        sample = Sample(
            data={"messages": prompt_msgs},
            task_type="text_sft",
            lora_name=effective_adapter_key,
            mode="evaluation",
            extra={"max_new_tokens": min(256, int(getattr(config, "max_new_tokens", 256) or 256)), "temperature": 0.0},
        )
        res = await inference_batcher.process(sample)
        completed += 1
        if progress_callback:
            progress_callback(20 + int((completed / total_items) * 70))
        pred_text = res.get("text", "") if isinstance(res, dict) else str(res)
        return {"_path": row["row_id"], "text": pred_text}

    predictions = await asyncio.gather(*(eval_row(r) for r in rows))

    if progress_callback:
        progress_callback(92)

    gt_dict: Dict[str, str] = {}
    prompt_dict: Dict[str, str] = {}
    for row in rows:
        rid = row["row_id"]
        msgs = row["messages"]
        gt_dict[rid] = str(msgs[-1].get("content") or "")
        user_parts = [str(m.get("content") or "") for m in msgs[:-1] if m.get("role") == "user"]
        prompt_dict[rid] = user_parts[-1] if user_parts else str(msgs[0].get("content") or "")

    metric_results = eval_metrics.evaluate_text_sft(list(predictions), gt_dict, prompts=prompt_dict)

    val_loss = None
    perplexity = None
    try:
        loss_res = await inference_batcher.process(
            Sample(
                data={"eval_rows": rows},
                task_type="text_sft",
                lora_name=effective_adapter_key,
                mode="eval_loss",
                extra={"max_seq_len": 2048},
            )
        )
        if isinstance(loss_res, dict) and loss_res.get("val_loss") is not None:
            val_loss = float(loss_res["val_loss"])
            perplexity = float(loss_res["perplexity"]) if loss_res.get("perplexity") is not None else None
            metric_results["valLoss"] = val_loss
    except Exception as e:
        print(f"[evaluation] Warning computing val_loss for {effective_adapter_key}: {e}")

    if progress_callback:
        progress_callback(100)

    out = {
        "session_id": session_id,
        "lora_name": lora_name,
        "adapter_key": effective_adapter_key,
        "task_type": "text-sft",
        "primaryMetric": metric_results.get("primaryMetric", "Token F1"),
        "primaryValue": metric_results.get("primaryValue", 0.0),
        "metrics": metric_results,
        "evaluatedCount": len(rows),
        "status": "completed",
    }
    if val_loss is not None:
        out["val_loss"] = val_loss
    if perplexity is not None:
        out["perplexity"] = perplexity
    return out


async def run_evaluation(
    session_id: str,
    lora_name: str,
    task_type: str,
    inference_batcher: InferenceBatcher,
    config: ServerConfig,
    lora_mgr: LoraManager,
    image_paths: Optional[List[str]] = None,
    target_set: str = "holdout",
    iou_threshold: float = 0.5,
    progress_callback=None,
    adapter_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates model predictions against ground truth annotations in session directory."""
    if progress_callback:
        progress_callback(5)

    effective_key = ensure_adapter_loaded(
        lora_mgr,
        session_id=session_id,
        lora_name=lora_name,
        adapter_key=adapter_key,
        config=config,
    )

    normalized_tt = task_type.replace("-", "_")
    if normalized_tt in ["text_sft", "text"]:
        return await _run_text_sft_evaluation(
            session_id=session_id,
            lora_name=lora_name,
            effective_adapter_key=effective_key,
            inference_batcher=inference_batcher,
            config=config,
            target_set=target_set,
            progress_callback=progress_callback,
        )

    storage_candidates = [config.local_storage_dir, config.gcs_mount_path]
    session_dir = None
    for candidate in storage_candidates:
        if not candidate:
            continue
        candidate_dir = os.path.join(candidate, f"source=user/session={session_id}")
        if os.path.exists(candidate_dir):
            session_dir = candidate_dir
            break

    if not session_dir or not os.path.exists(session_dir):
        raise FileNotFoundError(f"Session directory not found for session_id '{session_id}'")

    all_files = [os.path.join(session_dir, p) for p in os.listdir(session_dir)]
    annotations_paths = [p for p in all_files if "user_annotations" in p.lower()]
    gt_dict: Dict[str, Any] = {}

    for p in annotations_paths:
        try:
            with open(p) as f:
                ann = json.load(f)
            img_path = p.replace(".user_annotations", "").replace(".json", "")
            for tt in ["object-detection", "captioning", "ocr", "classification", "segmentation", "object_detection"]:
                img_path = img_path.replace(f".{tt}", "")

            if not os.path.exists(img_path):
                for ext in [".png", ".jpg", ".jpeg", ".webp", ".gif"]:
                    if os.path.exists(f"{img_path}{ext}"):
                        img_path = f"{img_path}{ext}"
                        break

            if normalized_tt in ["object_detection", "segmentation", "vision"]:
                gt_dict[img_path] = ann if isinstance(ann, list) else ann.get("objects", [])
            elif normalized_tt == "classification":
                gt_dict[img_path] = ann.get("classes", []) if isinstance(ann, dict) else ann
            elif normalized_tt == "ocr":
                gt_dict[img_path] = ann.get("ocr", "") if isinstance(ann, dict) else ann
            elif normalized_tt == "captioning":
                gt_dict[img_path] = ann.get("caption", "") if isinstance(ann, dict) else ann
            else:
                gt_dict[img_path] = ann
        except Exception as e:
            print(f"[evaluation] Error reading annotation {p}: {e}")

    # Filter target paths
    if image_paths and len(image_paths) > 0:
        target_set_paths = set(image_paths)
        gt_dict = {k: v for k, v in gt_dict.items() if k in target_set_paths or os.path.basename(k) in target_set_paths}
    else:
        holdout_paths = load_holdout_paths(session_id, storage_candidates)
        if target_set == "holdout" and holdout_paths:
            gt_dict = {k: v for k, v in gt_dict.items() if k in holdout_paths or os.path.basename(k) in holdout_paths}
        elif target_set == "train" and holdout_paths:
            gt_dict = {k: v for k, v in gt_dict.items() if k not in holdout_paths and os.path.basename(k) not in holdout_paths}

    if not gt_dict:
        raise ValueError(
            f"No ground-truth annotated images found for evaluation in session '{session_id}' (target_set={target_set})"
        )

    eval_paths = [p for p in gt_dict.keys() if os.path.exists(p)]
    if not eval_paths:
        raise FileNotFoundError("None of the ground-truth annotated images exist on disk")

    if progress_callback:
        progress_callback(20)

    known_classes = set()
    if normalized_tt in ["object_detection", "segmentation", "vision"]:
        for objs in gt_dict.values():
            for o in (objs if isinstance(objs, list) else []):
                if eval_metrics.is_valid_box(o):
                    cls_name = str(o.get("cls", "")).strip()
                    if cls_name:
                        known_classes.add(cls_name)
    elif normalized_tt == "classification":
        for c_list in gt_dict.values():
            for c in (c_list if isinstance(c_list, list) else [c_list]):
                c_str = str(c).strip()
                if c_str:
                    known_classes.add(c_str)

    total_items = len(eval_paths)
    completed = 0

    async def run_single_eval_item(pth: str):
        nonlocal completed
        sample = Sample(
            data=pth,
            task_type=normalized_tt,
            lora_name=effective_key,
            mode="single",
            extra={"classes": sorted(list(known_classes)) if known_classes else []},
        )
        res = await inference_batcher.process(sample)
        completed += 1
        if progress_callback:
            pct = 20 + int((completed / total_items) * 70)
            progress_callback(pct)
        return res

    raw_results = await asyncio.gather(*(run_single_eval_item(pth) for pth in eval_paths))
    results = []
    for pth, res in zip(eval_paths, raw_results):
        if isinstance(res, dict):
            res["_path"] = pth
            results.append(res)
        elif isinstance(res, list):
            for r in res:
                if isinstance(r, dict):
                    r["_path"] = pth
                    results.append(r)
        else:
            results.append({"_path": pth, "text": str(res)})

    if progress_callback:
        progress_callback(92)

    if normalized_tt in ["object_detection", "vision"]:
        metric_results = eval_metrics.evaluate_detection(results, gt_dict, iou_threshold=iou_threshold)
    elif normalized_tt == "classification":
        metric_results = eval_metrics.evaluate_classification(results, gt_dict, classes_list=list(known_classes))
    elif normalized_tt == "segmentation":
        metric_results = eval_metrics.evaluate_segmentation(results, gt_dict, iou_threshold=iou_threshold)
    elif normalized_tt == "ocr":
        metric_results = eval_metrics.evaluate_ocr(results, gt_dict)
    elif normalized_tt == "captioning":
        metric_results = eval_metrics.evaluate_captioning(results, gt_dict)
    else:
        metric_results = eval_metrics.evaluate_captioning(results, gt_dict)

    if progress_callback:
        progress_callback(100)

    return {
        "session_id": session_id,
        "lora_name": lora_name,
        "adapter_key": effective_key,
        "task_type": task_type,
        "primaryMetric": metric_results.get("primaryMetric", "Score"),
        "primaryValue": metric_results.get("primaryValue", 0.0),
        "metrics": metric_results,
        "evaluatedCount": len(eval_paths),
        "status": "completed",
    }
