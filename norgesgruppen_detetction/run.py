"""
NorgesGruppen Object Detection — Inference (Ensemble)
======================================================
Kjøres av konkurranse-serveren:
    python run.py --input /data/images --output /output/predictions.json
 
Ensemble av to modeller (1536px + 1280px) med WBF-fusjon.
Faller tilbake til best.onnx hvis ensemble-modellene mangler.
 
Basert på WBF-parametre som ga 0.9047.
"""
 
import argparse
import json
import re
import time
from pathlib import Path
 
import cv2
import numpy as np
import onnxruntime as ort
from ensemble_boxes import weighted_boxes_fusion
 
 
# ─── Konfigurasjon ──────────────────────────────────────────────────
# Modeller i prioritert rekkefølge
ENSEMBLE_MODELS = [
    {"path": "best_1536.onnx", "size": 1536},
    {"path": "best_1280.onnx", "size": 1280},
    {"path": "best_l_1536.onnx", "size": 1536},
]
FALLBACK_MODEL = "best.onnx"
 
# Parametre som ga 0.9047
CONFIDENCE_THRESHOLD = 0.09
NMS_IOU_THRESHOLD = 0.45
WBF_IOU_THRESHOLD = 0.52
WBF_SKIP_BOX_THRESHOLD = 0.01
FINAL_SCORE_THRESHOLD = 0.04
 
 
def extract_image_id(filename: str) -> int:
    match = re.search(r"(\d+)", Path(filename).stem)
    return int(match.group(1)) if match else 0
 
 
def letterbox(img, new_shape):
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nh, nw = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh = (new_shape - nh) / 2
    dw = (new_shape - nw) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img_padded, scale, (dw, dh)
 
 
def xywh_to_xyxy(boxes):
    result = np.zeros_like(boxes)
    result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return result
 
 
def nms(boxes, scores, iou_threshold):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return np.array(keep)
 
 
def postprocess(output, scale, pad, conf_threshold, orig_w, orig_h):
    predictions = output[0].squeeze(0).T
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]
 
    max_scores = class_scores.max(axis=1)
    class_ids = class_scores.argmax(axis=1)
 
    mask = max_scores > conf_threshold
    boxes_xywh = boxes_xywh[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]
 
    if len(boxes_xywh) == 0:
        return np.array([]).reshape(0, 4), np.array([]), np.array([])
 
    boxes_xyxy = xywh_to_xyxy(boxes_xywh)
    boxes_xyxy[:, 0] = (boxes_xyxy[:, 0] - pad[0]) / scale
    boxes_xyxy[:, 1] = (boxes_xyxy[:, 1] - pad[1]) / scale
    boxes_xyxy[:, 2] = (boxes_xyxy[:, 2] - pad[0]) / scale
    boxes_xyxy[:, 3] = (boxes_xyxy[:, 3] - pad[1]) / scale
 
    # Klipp til bilderamme
    boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, orig_w)
    boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, orig_h)
    boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, orig_w)
    boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, orig_h)
 
    return boxes_xyxy, max_scores, class_ids
 
 
def run_pass(session, input_name, img, model_size, orig_w, orig_h, flip=False):
    """Kjør ett inference-pass."""
    img_padded, scale, pad = letterbox(img, model_size)
    blob = img_padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, axis=0)
 
    if flip:
        blob = blob[:, :, :, ::-1].copy()
 
    outputs = session.run(None, {input_name: blob})
    boxes, scores, class_ids = postprocess(
        outputs, scale, pad, CONFIDENCE_THRESHOLD, orig_w, orig_h)
 
    if flip and len(boxes) > 0:
        boxes[:, 0], boxes[:, 2] = orig_w - boxes[:, 2], orig_w - boxes[:, 0]
 
    return boxes, scores, class_ids
 
 
def merge_with_wbf(all_boxes, all_scores, all_class_ids, img_w, img_h):
    """WBF-fusjon av alle passes fra alle modeller."""
    boxes_norm = []
    scores_list = []
    labels_list = []
 
    for b, s, c in zip(all_boxes, all_scores, all_class_ids):
        if len(b) == 0:
            continue
        bn = b / np.array([img_w, img_h, img_w, img_h])
        bn = np.clip(bn, 0, 1)
        boxes_norm.append(bn.tolist())
        scores_list.append(s.tolist())
        labels_list.append(c.tolist())
 
    if len(boxes_norm) == 0:
        return []
 
    boxes_wbf, scores_wbf, labels_wbf = weighted_boxes_fusion(
        boxes_norm, scores_list, labels_list,
        iou_thr=WBF_IOU_THRESHOLD,
        skip_box_thr=WBF_SKIP_BOX_THRESHOLD,
    )
 
    results = []
    for box, score, cls_id in zip(boxes_wbf, scores_wbf, labels_wbf):
        if score < FINAL_SCORE_THRESHOLD:
            continue
        x1, y1, x2, y2 = box * np.array([img_w, img_h, img_w, img_h])
        w = x2 - x1
        h = y2 - y1
        # Fjern urimelige bokser
        if w < 3 or h < 3:
            continue
        if w > img_w * 0.9 or h > img_h * 0.9:
            continue
        results.append({
            "category_id": int(cls_id),
            "bbox": [round(float(x1), 1), round(float(y1), 1),
                     round(float(w), 1), round(float(h), 1)],
            "score": round(float(score), 4),
        })
    return results
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
 
    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).parent
    start_time = time.time()
 
    # ─── Last modeller ───────────────────────────────────────────
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.inter_op_num_threads = 4
 
    sessions = []
 
    # Prøv ensemble-modeller først
    for m in ENSEMBLE_MODELS:
        mp = script_dir / m["path"]
        if mp.exists():
            sess = ort.InferenceSession(str(mp), sess_options,
                                        providers=providers)
            sessions.append({
                "session": sess,
                "input_name": sess.get_inputs()[0].name,
                "size": m["size"],
                "name": m["path"],
            })
            print(f"  Lastet: {m['path']} ({m['size']}px)")
 
    # Fallback til enkeltmodell
    if len(sessions) == 0:
        fb = script_dir / FALLBACK_MODEL
        if fb.exists():
            sess = ort.InferenceSession(str(fb), sess_options,
                                        providers=providers)
            shape = sess.get_inputs()[0].shape
            sz = shape[2] if isinstance(shape[2], int) else 1536
            sessions.append({
                "session": sess,
                "input_name": sess.get_inputs()[0].name,
                "size": sz,
                "name": FALLBACK_MODEL,
            })
            print(f"  Fallback: {FALLBACK_MODEL} ({sz}px)")
 
    if len(sessions) == 0:
        print("FEIL: Ingen modeller funnet!")
        with open(output_path, "w") as f:
            json.dump([], f)
        return
 
    n_passes = len(sessions) * 2  # original + flipp per modell
    print(f"  Providers: {sessions[0]['session'].get_providers()}")
    print(f"  Modeller: {len(sessions)}, Passes per bilde: {n_passes}")
 
    # ─── Kategori-mapping ────────────────────────────────────────
    mapping_file = script_dir / "idx_to_category_id.json"
    idx_to_cat = None
    if mapping_file.exists():
        with open(mapping_file) as f:
            idx_to_cat = {int(k): v for k, v in json.load(f).items()}
 
    # ─── Bilder ──────────────────────────────────────────────────
    image_files = sorted([
        f for f in input_dir.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ])
    print(f"  Bilder: {len(image_files)}")
 
    all_predictions = []
 
    for img_idx, img_path in enumerate(image_files):
        elapsed = time.time() - start_time
        if elapsed > 360 and img_idx > 0:
            print(f"  Timeout ({elapsed:.0f}s), stopper.")
            break
 
        image_id = extract_image_id(img_path.name)
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        orig_h, orig_w = img.shape[:2]
 
        all_boxes = []
        all_scores = []
        all_class_ids = []
 
        for i, m in enumerate(sessions):
            # Original pass — alltid
            boxes, scores, cids = run_pass(
                m["session"], m["input_name"], img, m["size"],
                orig_w, orig_h, flip=False)
            if len(boxes) > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_class_ids.append(cids)

            # Flipp — bare for de to første (viktigste) modellene
            if i < 2:
                boxes_f, scores_f, cids_f = run_pass(
                    m["session"], m["input_name"], img, m["size"],
                    orig_w, orig_h, flip=True)
                if len(boxes_f) > 0:
                    all_boxes.append(boxes_f)
                    all_scores.append(scores_f)
                    all_class_ids.append(cids_f)
 
        # WBF fusjon
        detections = merge_with_wbf(
            all_boxes, all_scores, all_class_ids, orig_w, orig_h)
 
        for det in detections:
            if idx_to_cat is not None:
                det["category_id"] = idx_to_cat.get(
                    det["category_id"], det["category_id"])
            det["image_id"] = image_id
            all_predictions.append(det)
 
        if (img_idx + 1) % 10 == 0 or img_idx == 0:
            elapsed = time.time() - start_time
            print(f"  [{img_idx+1}/{len(image_files)}] "
                  f"{img_path.name}: {len(detections)} det "
                  f"({elapsed:.1f}s)")
 
    with open(output_path, "w") as f:
        json.dump(all_predictions, f)
 
    elapsed = time.time() - start_time
    print(f"\nFerdig: {len(all_predictions)} pred, "
          f"{len(image_files)} bilder, {elapsed:.1f}s")
 
 
if __name__ == "__main__":
    main()
