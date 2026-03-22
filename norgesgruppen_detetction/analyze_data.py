"""
NorgesGruppen — Dataanalyse
=============================
Utforsk datasettet før trening.

Bruk:
    python analyze_data.py
"""

import json
from collections import Counter
from pathlib import Path


def main():
    ann_file = Path("data/annotations.json")
    if not ann_file.exists():
        print("Feil: Finner ikke data/annotations.json")
        print("Last ned og pakk ut datasettet først.")
        return

    with open(ann_file) as f:
        coco = json.load(f)

    images = coco["images"]
    annotations = coco["annotations"]
    categories = coco["categories"]

    print("=" * 60)
    print("DATASETT-OVERSIKT")
    print("=" * 60)
    print(f"Bilder:        {len(images)}")
    print(f"Annotasjoner:  {len(annotations)}")
    print(f"Kategorier:    {len(categories)}")
    print(f"Snitt ann/bilde: {len(annotations)/len(images):.1f}")

    # Bildestørrelser
    sizes = Counter((img["width"], img["height"]) for img in images)
    print(f"\nBildestørrelser:")
    for (w, h), count in sizes.most_common(5):
        print(f"  {w}x{h}: {count} bilder")

    # Kategori-fordeling
    cat_counts = Counter(ann["category_id"] for ann in annotations)
    cat_name = {c["id"]: c["name"] for c in categories}

    print(f"\nTopp 20 kategorier:")
    for cat_id, count in cat_counts.most_common(20):
        print(f"  [{cat_id:3d}] {cat_name[cat_id][:50]:50s} — {count}")

    # Sjekk unknown_product
    unknown_cats = [c for c in categories if "unknown" in c["name"].lower()]
    if unknown_cats:
        for uc in unknown_cats:
            count = cat_counts.get(uc["id"], 0)
            print(f"\n⚠ Ukjent-kategori: [{uc['id']}] \"{uc['name']}\" — {count} annotasjoner")

    # Kategorier med få eksempler
    rare = [(cid, cnt) for cid, cnt in cat_counts.items() if cnt < 5]
    print(f"\nKategorier med <5 eksempler: {len(rare)}")

    # Boksstørrelser
    areas = [ann["area"] for ann in annotations if "area" in ann]
    if areas:
        print(f"\nBoksstørrelser (area):")
        print(f"  Min:    {min(areas):.0f} px²")
        print(f"  Median: {sorted(areas)[len(areas)//2]:.0f} px²")
        print(f"  Max:    {max(areas):.0f} px²")

    # Korrigerte annotasjoner
    corrected = sum(1 for a in annotations if a.get("corrected", False))
    print(f"\nKorrigerte annotasjoner: {corrected}/{len(annotations)} "
          f"({100*corrected/len(annotations):.1f}%)")

    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()
