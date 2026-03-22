"""
NorgesGruppen Object Detection — Training (Ensemble)
======================================================
Trener to YOLOv8x-modeller for ensemble:
  - Modell A: 1536px (fanger findetaljer)
  - Modell B: 1280px (annerledes skala, mer robust)
 
Begge trenes på ALLE 248 bilder (ingen val split) i 200 epoker.
 
Bruk:
    python train.py
 
Output:
    - best_1536.onnx
    - best_1280.onnx  
    - idx_to_category_id.json
"""
 
import json
import os
import shutil
from pathlib import Path
from collections import defaultdict
 
import yaml
 
DATA_DIR = Path("data")
ANNOTATIONS_FILE = DATA_DIR / "annotations.json"
IMAGES_DIR = DATA_DIR / "images"
YOLO_DIR = Path("yolo_dataset")
 
EPOCHS = 100
DEVICE = 0
 
 
def load_coco_annotations(ann_file):
    print(f"Leser annotasjoner fra {ann_file}...")
    with open(ann_file) as f:
        coco = json.load(f)
    print(f"  {len(coco['images'])} bilder, "
          f"{len(coco['annotations'])} annotasjoner, "
          f"{len(coco['categories'])} kategorier")
    return coco
 
 
def coco_to_yolo(coco, output_dir, images_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
 
    img_lookup = {img["id"]: img for img in coco["images"]}
    cat_ids = sorted(set(c["id"] for c in coco["categories"]))
    cat_id_to_idx = {cid: idx for idx, cid in enumerate(cat_ids)}
    num_classes = len(cat_ids)
 
    # Lagre kategori-mapping for inference
    idx_to_cat = {idx: cid for cid, idx in cat_id_to_idx.items()}
    with open("idx_to_category_id.json", "w") as f:
        json.dump(idx_to_cat, f)
    print(f"  Kategori-mapping lagret: idx_to_category_id.json")
 
    anns_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
 
    image_ids = sorted(img_lookup.keys())
 
    # ALL data til train, 1 dummy-bilde til val (YOLO krever val)
    train_ids = set(image_ids)
    val_ids = {image_ids[0]}
 
    print(f"  Train: {len(train_ids)} bilder (all data)")
 
    for split, ids in [("train", train_ids), ("val", val_ids)]:
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
 
        for img_id in sorted(ids):
            img_info = img_lookup[img_id]
            fname = img_info["file_name"]
            w, h = img_info["width"], img_info["height"]
 
            src = (images_dir / fname).resolve()
            dst = img_dir / fname
            if src.exists():
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(src, dst)
 
            stem = Path(fname).stem
            label_path = lbl_dir / f"{stem}.txt"
            lines = []
            for ann in anns_by_image.get(img_id, []):
                cx = (ann["bbox"][0] + ann["bbox"][2] / 2) / w
                cy = (ann["bbox"][1] + ann["bbox"][3] / 2) / h
                bw = ann["bbox"][2] / w
                bh = ann["bbox"][3] / h
                cls_idx = cat_id_to_idx[ann["category_id"]]
                lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            label_path.write_text("\n".join(lines))
 
    cat_names = {cat_id_to_idx[c["id"]]: c["name"] for c in coco["categories"]}
    return num_classes, cat_names
 
 
def train_model(yaml_path, img_size, run_name):
    """Tren én modell med gitte parametre."""
    from ultralytics import YOLO
 
    print(f"\n{'='*60}")
    print(f"  {run_name}: YOLOv8x @ {img_size}px, {EPOCHS} epoker, ALL data")
    print(f"  Patience=0 (kjører alle epoker)")
    print(f"{'='*60}\n")
 
    model = YOLO("yolov8l.pt")
    model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=img_size,
        batch=-1,
        device=DEVICE,
        patience=0,
        workers=8,
        cache=True,
        amp=True,
        # Augmentering
        mosaic=1.0,
        close_mosaic=20,
        mixup=0.15,
        copy_paste=0.3,
        degrees=3.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0001,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        erasing=0.1,
        # Optimalisering
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.005,
        dropout=0.1,
        weight_decay=0.0005,
        warmup_epochs=5,
        cos_lr=True,
        # Lagring
        project="runs",
        name=run_name,
        save=True,
        save_period=-1,
        plots=True,
        verbose=True,
    )
 
    return Path(f"runs/{run_name}/weights/last.pt")
 
 
def export_onnx(pt_path, img_size, output_name):
    """Eksporter .pt → .onnx"""
    from ultralytics import YOLO
    print(f"\nEksporterer {pt_path} → {output_name} ({img_size}px)...")
    model = YOLO(str(pt_path))
    model.export(format="onnx", imgsz=img_size, opset=17, simplify=True)
    onnx_src = pt_path.with_suffix(".onnx")
    if onnx_src.exists():
        shutil.copy2(onnx_src, output_name)
        sz = Path(output_name).stat().st_size / 1e6
        print(f"  ✓ {output_name} ({sz:.1f} MB)")
    else:
        print(f"  FEIL: Eksport feilet for {output_name}")
 
 
def main():
    # 1. Forbered datasett (én gang, brukes av begge modeller)
    coco = load_coco_annotations(ANNOTATIONS_FILE)
 
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    num_classes, cat_names = coco_to_yolo(coco, YOLO_DIR, IMAGES_DIR)
 
    yaml_path = YOLO_DIR / "dataset.yaml"
    config = {
        "path": str(YOLO_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": num_classes,
        "names": cat_names,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
 
    # 2. Tren modell A: 1536px
    print("\n" + "█" * 60)
    print("  MODELL A: 1536px")
    print("█" * 60)
    last_a = train_model(yaml_path, img_size=1536, run_name="final_l_1536")
    if last_a.exists():
        shutil.copy2(last_a, "best_l_1536.pt")
        export_onnx(Path("best_l_1536.pt"), 1536, "best_l_1536.onnx")
 
    # 3. Tren modell B: 1280px
    # print("\n" + "█" * 60)
    # print("  MODELL B: 1280px")
    # print("█" * 60)
    # last_b = train_model(yaml_path, img_size=1280, run_name="final_1280")
    # if last_b.exists():
    #     shutil.copy2(last_b, "best_1280.pt")
    #     export_onnx(Path("best_1280.pt"), 1280, "best_1280.onnx")
 
    # 4. Kopier også 1536 som best.onnx (fallback)
    if Path("best_1536.onnx").exists():
        shutil.copy2("best_1536.onnx", "best.onnx")
 
    # 5. Oppsummering
    print("\n" + "=" * 60)
    print("✓ Trening ferdig! Filer for innlevering:")
    print("=" * 60)
    for f in ["best_1536.onnx", "best_1280.onnx", "best.onnx",
              "idx_to_category_id.json"]:
        if Path(f).exists():
            sz = Path(f).stat().st_size / 1e6
            print(f"  ✓ {f} ({sz:.1f} MB)")
        else:
            print(f"  ✗ {f} MANGLER")
    print("\n  Bruk run.py med ensemble for inference.")
 
 
if __name__ == "__main__":
    main()