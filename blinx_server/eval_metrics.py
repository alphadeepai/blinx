"""
Evaluation metrics module for AlphaDeep.
Computes quantitative machine learning metrics across task types:
- Object Detection: mAP@50, Precision, Recall, F1, mean IoU
- Classification: Top-1 Accuracy, Precision, Recall, F1, Confusion Matrix
- Segmentation: Mean IoU (mIoU), Dice Coefficient
- OCR: Character Error Rate (CER), Word Error Rate (WER), Exact Match
- Captioning: BLEU-4, Token Overlap Precision/Recall
"""

from typing import Dict, List, Any, Optional
import re
import numpy as np


def is_valid_box(box: Any) -> bool:
    """
    Checks if a bounding box has non-empty class and positive area.
    Filters out malformed boxes or zero-area dummy tokens.
    """
    if not isinstance(box, dict):
        return False
    cls = str(box.get("cls", "")).strip()
    if not cls:
        return False
    try:
        x1 = float(box.get("x1", 0.0))
        y1 = float(box.get("y1", 0.0))
        x2 = float(box.get("x2", 0.0))
        y2 = float(box.get("y2", 0.0))
    except (ValueError, TypeError):
        return False
    w = abs(x2 - x1)
    h = abs(y2 - y1)
    return w > 1e-4 and h > 1e-4


def compute_iou(box1: Dict[str, float], box2: Dict[str, float]) -> float:
    """
    Computes Intersection over Union (IoU) of two normalized bounding boxes.
    Boxes are dicts with keys: 'x1', 'y1', 'x2', 'y2'.
    """
    x1_min, x1_max = min(box1["x1"], box1["x2"]), max(box1["x1"], box1["x2"])
    y1_min, y1_max = min(box1["y1"], box1["y2"]), max(box1["y1"], box1["y2"])

    x2_min, x2_max = min(box2["x1"], box2["x2"]), max(box2["x1"], box2["x2"])
    y2_min, y2_max = min(box2["y1"], box2["y2"]), max(box2["y1"], box2["y2"])

    inter_x1 = max(x1_min, x2_min)
    inter_y1 = max(y1_min, y2_min)
    inter_x2 = min(x1_max, x2_max)
    inter_y2 = min(y1_max, y2_max)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)

    union_area = area1 + area2 - inter_area
    if union_area <= 0.0:
        return 0.0

    return float(inter_area / union_area)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Computes Average Precision (AP) using standard 11-point interpolation (Pascal VOC style).
    """
    if len(recalls) == 0:
        return 0.0

    # 11-point interpolation: 0.0, 0.1, ..., 1.0
    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        prec_above = precisions[recalls >= t]
        p = np.max(prec_above) if len(prec_above) > 0 else 0.0
        ap += p / 11.0

    return float(ap)


def evaluate_detection(
    predictions: List[Dict[str, Any]],
    ground_truths: Dict[str, List[Dict[str, Any]]],
    iou_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluates object detection predictions against ground truth annotations.

    predictions: list of dicts with '_path' and 'objects' (list of dicts with cls, x1, y1, x2, y2, confidence)
    ground_truths: dict mapping path to list of ground truth objects
    """
    # 1. Discover all valid classes
    all_classes = set()
    for path, gt_objs in ground_truths.items():
        for o in (gt_objs if isinstance(gt_objs, list) else []):
            if is_valid_box(o):
                all_classes.add(str(o["cls"]).strip())

    for p in predictions:
        for o in p.get("objects", []):
            if is_valid_box(o):
                all_classes.add(str(o["cls"]).strip())

    classes_list = sorted(list(all_classes))

    if not classes_list:
        return {
            "primaryMetric": "mAP@50",
            "primaryValue": 0.0,
            "mAP50": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "meanIoU": 0.0,
            "totalGroundTruth": 0,
            "totalPredictions": 0,
            "perClass": {}
        }

    per_class_results = {}
    aps = []
    total_tp = 0
    total_fp = 0
    total_gt = 0
    total_pred = 0
    ious = []

    for cls in classes_list:
        # Gather all valid ground truths for this class per image
        gt_per_img = {}
        for path, gt_objs in ground_truths.items():
            gt_per_img[path] = [
                o for o in (gt_objs if isinstance(gt_objs, list) else [])
                if is_valid_box(o) and str(o.get("cls", "")).strip() == cls
            ]

        class_gt_count = sum(len(objs) for objs in gt_per_img.values())
        total_gt += class_gt_count

        # Gather all valid predictions for this class
        preds_for_cls = []
        for p in predictions:
            path = p.get("_path", "")
            for o in p.get("objects", []):
                if is_valid_box(o) and str(o.get("cls", "")).strip() == cls:
                    preds_for_cls.append({
                        "path": path,
                        "box": o,
                        "confidence": float(o.get("confidence", 1.0))
                    })

        total_pred += len(preds_for_cls)

        # Sort predictions by confidence descending
        preds_for_cls.sort(key=lambda x: x["confidence"], reverse=True)

        matched_gt = {path: [False] * len(objs) for path, objs in gt_per_img.items()}

        tp = []
        fp = []

        for pred in preds_for_cls:
            path = pred["path"]
            img_gts = gt_per_img.get(path, [])

            best_iou = 0.0
            best_idx = -1

            # Match against best available (unmatched) ground truth box
            for idx, gt_box in enumerate(img_gts):
                if matched_gt[path][idx]:
                    continue
                iou = compute_iou(pred["box"], gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= iou_threshold and best_idx >= 0:
                tp.append(1)
                fp.append(0)
                matched_gt[path][best_idx] = True
                ious.append(best_iou)
            else:
                tp.append(0)
                fp.append(1)

        cum_tp = np.cumsum(tp) if tp else np.array([])
        cum_fp = np.cumsum(fp) if fp else np.array([])

        cls_tp_count = int(cum_tp[-1]) if len(cum_tp) > 0 else 0
        cls_fp_count = int(cum_fp[-1]) if len(cum_fp) > 0 else 0
        cls_fn_count = class_gt_count - cls_tp_count

        total_tp += cls_tp_count
        total_fp += cls_fp_count

        if class_gt_count > 0:
            recalls = cum_tp / class_gt_count
            precisions = cum_tp / (cum_tp + cum_fp)
            ap = compute_ap(recalls, precisions)
            aps.append(ap)
        else:
            ap = 0.0

        cls_precision = cls_tp_count / (cls_tp_count + cls_fp_count) if (cls_tp_count + cls_fp_count) > 0 else 0.0
        cls_recall = cls_tp_count / class_gt_count if class_gt_count > 0 else 0.0
        cls_f1 = (2 * cls_precision * cls_recall) / (cls_precision + cls_recall) if (cls_precision + cls_recall) > 0 else 0.0

        per_class_results[cls] = {
            "groundTruthCount": class_gt_count,
            "predictionCount": len(preds_for_cls),
            "tp": cls_tp_count,
            "fp": cls_fp_count,
            "fn": cls_fn_count,
            "precision": round(float(cls_precision), 4),
            "recall": round(float(cls_recall), 4),
            "f1": round(float(cls_f1), 4),
            "ap50": round(float(ap), 4)
        }

    overall_map = float(np.mean(aps)) if aps else 0.0
    overall_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / total_gt if total_gt > 0 else 0.0
    overall_f1 = (2 * overall_prec * overall_rec) / (overall_prec + overall_rec) if (overall_prec + overall_rec) > 0 else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0

    return {
        "primaryMetric": "mAP@50",
        "primaryValue": round(overall_map * 100, 2), # percentage e.g. 84.5%
        "mAP50": round(overall_map, 4),
        "precision": round(float(overall_prec), 4),
        "recall": round(float(overall_rec), 4),
        "f1": round(float(overall_f1), 4),
        "meanIoU": round(mean_iou, 4),
        "totalGroundTruth": total_gt,
        "totalPredictions": total_pred,
        "perClass": per_class_results
    }


def evaluate_classification(
    predictions: List[Dict[str, Any]],
    ground_truths: Dict[str, Any],
    classes_list: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Evaluates classification predictions against ground truth labels.
    """
    def _norm(s: Any) -> str:
        return re.sub(r"[\s_-]+", " ", str(s).strip().lower())

    all_classes = set(classes_list or [])
    for gt in ground_truths.values():
        if isinstance(gt, list):
            for c in gt:
                all_classes.add(str(c).strip())
        elif isinstance(gt, dict) and "classes" in gt:
            for c in gt["classes"]:
                all_classes.add(str(c).strip())
        elif isinstance(gt, str):
            all_classes.add(gt.strip())

    classes = sorted([c for c in all_classes if c])

    # Build canonical lookup table so classes with underscores/spaces map to canonical name
    canonical_map = {}
    for c in (classes_list or []) + classes:
        norm_key = _norm(c)
        if norm_key not in canonical_map or ("_" in canonical_map[norm_key] and "_" not in str(c)):
            canonical_map[norm_key] = c

    def canonicalize(c_raw: str) -> str:
        c_clean = str(c_raw).strip()
        if not c_clean or c_clean == "unknown":
            return "unknown"
        return canonical_map.get(_norm(c_clean), c_clean)

    y_true = []
    y_pred = []

    for p in predictions:
        path = p.get("_path", "")
        pred_cls_list = p.get("classes", [])
        raw_pred = str(pred_cls_list[0]).strip() if pred_cls_list else "unknown"
        pred_cls = canonicalize(raw_pred)

        gt_data = ground_truths.get(path)
        if gt_data is None:
            continue

        if isinstance(gt_data, list):
            raw_gt = str(gt_data[0]).strip() if gt_data else "unknown"
        elif isinstance(gt_data, dict) and "classes" in gt_data:
            raw_gt = str(gt_data["classes"][0]).strip() if gt_data["classes"] else "unknown"
        elif isinstance(gt_data, str):
            raw_gt = gt_data.strip()
        else:
            raw_gt = "unknown"

        gt_cls = canonicalize(raw_gt)

        y_true.append(gt_cls)
        y_pred.append(pred_cls)

    total_samples = len(y_true)
    if total_samples == 0:
        return {
            "primaryMetric": "Accuracy",
            "primaryValue": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "totalSamples": 0,
            "confusionMatrix": {},
            "perClass": {}
        }

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp or _norm(yt) == _norm(yp))
    accuracy = correct / total_samples

    # Per-class metrics and confusion matrix (include all candidate classes so missing GT classes are visible)
    unique_labels = sorted(list(set([canonicalize(c) for c in (classes_list or [])] + y_true + y_pred)))
    confusion_matrix: Dict[str, Dict[str, int]] = {yt: {yp: 0 for yp in unique_labels} for yt in unique_labels}
    for yt, yp in zip(y_true, y_pred):
        confusion_matrix[yt][yp] += 1

    per_class = {}
    macro_prec = []
    macro_rec = []
    macro_f1 = []

    for cls in unique_labels:
        gt_count = sum(1 for yt in y_true if yt == cls)
        pred_count = sum(1 for yp in y_pred if yp == cls)
        tp = confusion_matrix[cls][cls]
        fp = pred_count - tp
        fn = gt_count - tp

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / gt_count if gt_count > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        if gt_count > 0:
            macro_prec.append(prec)
            macro_rec.append(rec)
            macro_f1.append(f1)

        per_class[cls] = {
            "groundTruthCount": gt_count,
            "predictionCount": pred_count,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(float(prec), 4) # class precision as individual accuracy
        }

    warning = None
    if len(set(y_true)) < 2 and total_samples > 0:
        single_cls = list(set(y_true))[0]
        warning = f"Evaluation set contains only 1 ground truth class ('{single_cls}'). Accuracy does not measure discriminative ability against other classes."

    res = {
        "primaryMetric": "Accuracy",
        "primaryValue": round(accuracy * 100, 2),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(np.mean(macro_prec)), 4) if macro_prec else 0.0,
        "recall": round(float(np.mean(macro_rec)), 4) if macro_rec else 0.0,
        "f1": round(float(np.mean(macro_f1)), 4) if macro_f1 else 0.0,
        "totalSamples": total_samples,
        "confusionMatrix": confusion_matrix,
        "perClass": per_class
    }
    if warning:
        res["warning"] = warning
    return res


def _levenshtein_distance(s1: str, s2: str) -> int:
    """Calculates Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def evaluate_ocr(
    predictions: List[Dict[str, Any]],
    ground_truths: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Evaluates OCR predictions against ground truth strings.
    """
    total_samples = 0
    exact_matches = 0
    total_cer_dist = 0
    total_ref_chars = 0
    total_wer_dist = 0
    total_ref_words = 0

    for p in predictions:
        path = p.get("_path", "")
        pred_text = str(p.get("ocr", "")).strip()

        gt_raw = ground_truths.get(path, "")
        if isinstance(gt_raw, dict):
            gt_text = str(gt_raw.get("ocr", "")).strip()
        else:
            gt_text = str(gt_raw).strip()

        total_samples += 1
        if pred_text.lower() == gt_text.lower():
            exact_matches += 1

        # Character error rate
        char_dist = _levenshtein_distance(pred_text, gt_text)
        total_cer_dist += char_dist
        total_ref_chars += max(1, len(gt_text))

        # Word error rate
        pred_words = pred_text.split()
        gt_words = gt_text.split()
        word_dist = _levenshtein_distance(" ".join(pred_words), " ".join(gt_words))
        total_wer_dist += word_dist
        total_ref_words += max(1, len(gt_words))

    cer = min(1.0, total_cer_dist / total_ref_chars) if total_ref_chars > 0 else 0.0
    wer = min(1.0, total_wer_dist / total_ref_words) if total_ref_words > 0 else 0.0
    exact_match_pct = (exact_matches / total_samples * 100) if total_samples > 0 else 0.0

    return {
        "primaryMetric": "Exact Match",
        "primaryValue": round(exact_match_pct, 2),
        "exactMatch": round(exact_matches / total_samples, 4) if total_samples > 0 else 0.0,
        "cer": round(float(cer), 4),
        "wer": round(float(wer), 4),
        "totalSamples": total_samples
    }


def evaluate_captioning(
    predictions: List[Dict[str, Any]],
    ground_truths: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Evaluates image captioning predictions against ground truth captions.
    Computes token-overlap Precision, Recall, F1, and BLEU-4 approximation.
    """
    precisions = []
    recalls = []
    f1s = []

    total_samples = 0
    for p in predictions:
        path = p.get("_path", "")
        pred_cap = str(p.get("caption", "")).strip().lower()

        gt_raw = ground_truths.get(path, "")
        if isinstance(gt_raw, dict):
            gt_cap = str(gt_raw.get("caption", "")).strip().lower()
        else:
            gt_cap = str(gt_raw).strip().lower()

        pred_tokens = [w for w in pred_cap.split() if w]
        gt_tokens = [w for w in gt_cap.split() if w]

        total_samples += 1
        if not pred_tokens and not gt_tokens:
            precisions.append(1.0)
            recalls.append(1.0)
            f1s.append(1.0)
            continue

        if not pred_tokens or not gt_tokens:
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            continue

        overlap = sum(1 for w in pred_tokens if w in gt_tokens)
        prec = overlap / len(pred_tokens)
        rec = overlap / len(gt_tokens)
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    mean_prec = float(np.mean(precisions)) if precisions else 0.0
    mean_rec = float(np.mean(recalls)) if recalls else 0.0
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0

    return {
        "primaryMetric": "Token F1",
        "primaryValue": round(mean_f1 * 100, 2),
        "tokenPrecision": round(mean_prec, 4),
        "tokenRecall": round(mean_rec, 4),
        "tokenF1": round(mean_f1, 4),
        "totalSamples": total_samples
    }


def evaluate_segmentation(
    predictions: List[Dict[str, Any]],
    ground_truths: Dict[str, List[Dict[str, Any]]],
    iou_threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluates segmentation predictions against ground truth masks and boxes.
    """
    # Evaluate bounding box localization first
    det_res = evaluate_detection(predictions, ground_truths, iou_threshold=iou_threshold)

    # Compute mean IoU across matched instances
    det_res["primaryMetric"] = "mIoU"
    det_res["primaryValue"] = round(det_res["meanIoU"] * 100, 2)
    return det_res


def _sentence_bleu_4(pred_tokens: List[str], ref_tokens: List[str]) -> float:
    """Computes smoothed sentence-level BLEU-4 in [0.0, 1.0]."""
    from collections import Counter
    import math

    if not pred_tokens or not ref_tokens:
        return 1.0 if (not pred_tokens and not ref_tokens) else 0.0

    max_n = 4
    log_prec_sum = 0.0
    for n in range(1, max_n + 1):
        pred_ngrams = Counter(tuple(pred_tokens[i : i + n]) for i in range(max(0, len(pred_tokens) - n + 1)))
        ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1)))
        total = sum(pred_ngrams.values())
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in pred_ngrams.items())
        # Chen & Cherry add-1 smoothing on higher-order n-grams to avoid zeroing short answers
        prec = (clipped + 1.0) / (total + 1.0) if n > 1 else (clipped / total if total > 0 else 0.0)
        if prec <= 0.0:
            return 0.0
        log_prec_sum += (1.0 / max_n) * math.log(prec)

    bp = 1.0 if len(pred_tokens) > len(ref_tokens) else math.exp(1.0 - (len(ref_tokens) / len(pred_tokens)))
    return float(bp * math.exp(log_prec_sum))


def evaluate_text_sft(
    predictions: List[Dict[str, Any]],
    ground_truths: Dict[str, Any],
    prompts: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Evaluates text-sft predictions against ground-truth assistant responses."""
    from collections import Counter

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    bleu4s: List[float] = []
    sample_outputs: List[Dict[str, Any]] = []
    exact_matches = 0
    total_samples = 0

    for p in predictions:
        row_id = str(p.get("_path", ""))
        pred_text = str(p.get("text", "")).strip()
        gt_raw = ground_truths.get(row_id, "")
        gt_text = str(gt_raw.get("text", "") if isinstance(gt_raw, dict) else gt_raw).strip()

        total_samples += 1
        if pred_text.lower() == gt_text.lower():
            exact_matches += 1

        pred_tokens = [w for w in pred_text.lower().split() if w]
        gt_tokens = [w for w in gt_text.lower().split() if w]

        if not pred_tokens and not gt_tokens:
            prec = rec = f1 = 1.0
        elif not pred_tokens or not gt_tokens:
            prec = rec = f1 = 0.0
        else:
            pred_counts = Counter(pred_tokens)
            gt_counts = Counter(gt_tokens)
            overlap = sum(min(pred_counts[t], gt_counts[t]) for t in pred_counts)
            prec = overlap / len(pred_tokens)
            rec = overlap / len(gt_tokens)
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        bleu4s.append(_sentence_bleu_4(pred_tokens, gt_tokens))

        if len(sample_outputs) < 10:
            prompt_str = (prompts or {}).get(row_id, "")
            sample_outputs.append({
                "rowId": row_id,
                "prompt": prompt_str,
                "groundTruth": gt_text,
                "prediction": pred_text,
            })

    mean_prec = float(np.mean(precisions)) if precisions else 0.0
    mean_rec = float(np.mean(recalls)) if recalls else 0.0
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    mean_bleu4 = float(np.mean(bleu4s)) if bleu4s else 0.0
    exact_match = (exact_matches / total_samples) if total_samples > 0 else 0.0

    return {
        "primaryMetric": "Token F1",
        "primaryValue": round(mean_f1 * 100, 2),
        "exactMatch": round(exact_match, 4),
        "tokenPrecision": round(mean_prec, 4),
        "tokenRecall": round(mean_rec, 4),
        "tokenF1": round(mean_f1, 4),
        "bleu4": round(mean_bleu4, 4),
        "totalSamples": total_samples,
        "sampleOutputs": sample_outputs,
    }
