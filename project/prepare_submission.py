import json
import zipfile
from pathlib import Path
 
 
def create_category_mapping(annotations_file: Path, output_file: Path):
    with open(annotations_file) as f:
        coco = json.load(f)
    cat_ids = sorted(set(c["id"] for c in coco["categories"]))
    idx_to_cat = {idx: cid for idx, cid in enumerate(cat_ids)}
    with open(output_file, "w") as f:
        json.dump(idx_to_cat, f)
    print(f"Kategori-mapping lagret: {len(idx_to_cat)} klasser → {output_file}")
 
 
def create_submission_zip(output_name: str = "submission.zip"):
    # Lag kategori-mapping hvis den ikke finnes
    ann_file = Path("data/annotations.json")
    mapping_file = Path("idx_to_category_id.json")
    if not mapping_file.exists() and ann_file.exists():
        create_category_mapping(ann_file, mapping_file)
 
    # Filer som MÅ være med
    required = ["run.py", "idx_to_category_id.json"]
 
    # Modeller — ensemble eller fallback
    model_files = []
    if Path("best_1536.onnx").exists() and Path("best_1280.onnx").exists():
        model_files = ["best_1536.onnx", "best_1280.onnx"]
        if Path("best_l_1536.onnx").exists():
            model_files.append("best_l_1536.onnx")
            print("  Modus: ENSEMBLE (1536 + 1280 + l_1536)")
        else:
            print("  Modus: ENSEMBLE (1536 + 1280)")
    elif Path("best.onnx").exists():
        model_files = ["best.onnx"]
        print("  Modus: ENKELTMODELL (best.onnx)")
    else:
        raise FileNotFoundError("Ingen modell funnet!")
 
    # Sjekk at alt finnes
    for f in required:
        if not Path(f).exists():
            raise FileNotFoundError(f"Mangler {f}!")
 
    # ensemble_boxes pakke
    eb_dir = Path("ensemble_boxes")
    if not eb_dir.exists():
        raise FileNotFoundError(
            "Mangler ensemble_boxes/ mappen!\n"
            "Kjør: cp -r /fp/homes01/u01/ec-ogskeie/project/venv/lib/python3.12/site-packages/ensemble_boxes ."
        )
 
    with zipfile.ZipFile(output_name, "w", zipfile.ZIP_DEFLATED) as zf:
        # Legg til hoverfiler
        for f in required + model_files:
            p = Path(f)
            zf.write(p, p.name)
            sz = p.stat().st_size / (1024 * 1024)
            print(f"  + {p.name} ({sz:.1f} MB)")
 
        # Legg til ensemble_boxes pakke
        eb_count = 0
        for fp in sorted(eb_dir.rglob("*")):
            if fp.is_file() and "__pycache__" not in str(fp):
                zf.write(fp, str(fp))
                eb_count += 1
        print(f"  + ensemble_boxes/ ({eb_count} filer)")
 
    zip_size = Path(output_name).stat().st_size / (1024 * 1024)
    print(f"\n✓ {output_name} ({zip_size:.1f} MB)")
 
 
if __name__ == "__main__":
    create_submission_zip()