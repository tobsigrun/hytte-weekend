"""
NorgesGruppen — Lokal evaluering
==================================
Evaluerer run.py-prediksjoner mot val-settet.
Beregner mAP og simulerer konkurranse-scoring:
  70% deteksjon + 30% klassifisering

Bruk:
    python evaluate_local.py
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# ─── Konfigurasjon ──────────────────────────────────────────────────
PREDICTIONS_DIR = Path("predictions")
ANNOTATIONS_FILE = Path("data/annotations.json")
YOLO_VAL_IMAGES = Path("yolo_dataset/images/val")
IOU_THRESHOLD = 0.5


def load_ground_truth(ann_file: Path, val_image_dir: Path) -> dict:
    """Last ground truth for val-bilder."""
    with open(ann_file) as f:
        coco = json.load(f)

    # Finn hvilke bilder som er i val-settet
    val_filenames = {f.name for f in val_image_dir.iterdir()
                     if f.suffix.lower() in {".jpg", ".jpeg", ".png"}}

    img_id_to_name = {}
    val_img_ids = set()
    for img in coco["images"]:
        img_id_to_name[img["id"]] = img["file_name"]
        if img["file_name"] in val_filenames:
            val_img_ids.add(img["id"])

    # Grupper annotasjoner per bilde
    gt_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] in val_img_ids:
            fname = img_id_to_name[ann["image_id"]]
            gt_by_image[Path(fname).stem].append({
                "bbox": ann["bbox"],  # [x, y, w, h]
                "category_id": ann["category_id"],
            })

    print(f"Val-sett: {len(val_img_ids)} bilder, "
          f"{sum(len(v) for v in gt_by_image.values())} annotasjoner")
    return gt_by_image


def compute_iou(box1, box2):
    """Beregn IoU mellom to bokser i [x, y, w, h]-format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def evaluate(gt_by_image: dict, pred_dir: Path):
    """
    Evaluer prediksjoner.
    
    Scorer:
    - Deteksjon:      Fant vi produktet? (IoU >= 0.5)
    - Klassifisering:  Riktig kategori? (gitt korrekt deteksjon)
    """
    total_gt = 0
    total_detected = 0
    total_classified = 0
    total_predictions = 0
    false_positives = 0

    per_image_results = []

    for image_stem, gt_boxes in gt_by_image.items():
        pred_file = pred_dir / f"{image_stem}.json"
        if not pred_file.exists():
            total_gt += len(gt_boxes)
            per_image_results.append({
                "image": image_stem,
                "gt": len(gt_boxes),
                "detected": 0,
                "classified": 0,
                "predictions": 0,
            })
            continue

        with open(pred_file) as f:
            predictions = json.load(f)

        # Sorter prediksjoner etter score (høyest først)
        predictions.sort(key=lambda p: p.get("score", 0), reverse=True)
        total_predictions += len(predictions)

        # Match prediksjoner til ground truth (greedy)
        matched_gt = set()
        img_detected = 0
        img_classified = 0

        for pred in predictions:
            best_iou = 0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                iou = compute_iou(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= IOU_THRESHOLD and best_gt_idx >= 0:
                matched_gt.add(best_gt_idx)
                img_detected += 1

                # Sjekk klassifisering
                if pred["category_id"] == gt_boxes[best_gt_idx]["category_id"]:
                    img_classified += 1
            else:
                false_positives += 1

        total_gt += len(gt_boxes)
        total_detected += img_detected
        total_classified += img_classified

        per_image_results.append({
            "image": image_stem,
            "gt": len(gt_boxes),
            "detected": img_detected,
            "classified": img_classified,
            "predictions": len(predictions),
        })

    # ─── Resultater ────────────────────────────────────────────
    recall = total_detected / total_gt if total_gt > 0 else 0
    precision = total_detected / total_predictions if total_predictions > 0 else 0
    cls_accuracy = total_classified / total_detected if total_detected > 0 else 0

    # Simulert konkurranse-score
    detection_score = recall  # Forenklet: recall som deteksjon-score
    classification_score = cls_accuracy
    total_score = 0.7 * detection_score + 0.3 * classification_score

    print(f"\n{'='*60}")
    print(f"EVALUERINGS-RESULTATER")
    print(f"{'='*60}")
    print(f"Ground truth bokser:   {total_gt}")
    print(f"Prediksjoner totalt:   {total_predictions}")
    print(f"Korrekt detektert:     {total_detected}")
    print(f"Korrekt klassifisert:  {total_classified}")
    print(f"Falske positive:       {false_positives}")
    print(f"")
    print(f"Deteksjon (recall):    {recall:.4f}  ({total_detected}/{total_gt})")
    print(f"Precision:             {precision:.4f}")
    print(f"Klassifiseringsnøyaktighet: {cls_accuracy:.4f}")
    print(f"")
    print(f"{'─'*60}")
    print(f"Estimert konkurranse-score:")
    print(f"  Deteksjon  (70%):    {detection_score:.4f} × 0.7 = {0.7*detection_score:.4f}")
    print(f"  Klassifis. (30%):    {classification_score:.4f} × 0.3 = {0.3*classification_score:.4f}")
    print(f"  TOTAL:               {total_score:.4f}")
    print(f"{'='*60}")

    # Vis dårligste bilder
    per_image_results.sort(key=lambda r: r["detected"] / max(r["gt"], 1))
    print(f"\nDårligste bilder (lavest deteksjonsrate):")
    for r in per_image_results[:5]:
        det_rate = r["detected"] / max(r["gt"], 1)
        print(f"  {r['image']}: {r['detected']}/{r['gt']} detektert "
              f"({det_rate:.0%}), {r['classified']} klassifisert")

    return total_score


def main():
    if not ANNOTATIONS_FILE.exists():
        print(f"Feil: Finner ikke {ANNOTATIONS_FILE}")
        return
    if not PREDICTIONS_DIR.exists():
        print(f"Feil: Finner ikke {PREDICTIONS_DIR}")
        print("Kjør først: python run.py --input yolo_dataset/images/val --output predictions/")
        return
    if not YOLO_VAL_IMAGES.exists():
        print(f"Feil: Finner ikke {YOLO_VAL_IMAGES}")
        print("Kjør først: python train.py (for å generere val-splitt)")
        return

    gt = load_ground_truth(ANNOTATIONS_FILE, YOLO_VAL_IMAGES)
    score = evaluate(gt, PREDICTIONS_DIR)


if __name__ == "__main__":
    main()
