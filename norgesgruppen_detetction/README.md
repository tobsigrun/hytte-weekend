# NorgesGruppen Object Detection — Løsning

Objektdeteksjon av dagligvareprodukter på butikkhyller med **YOLOv8x** på UiO Fox HPC.

---

## Hurtigstart (Fox)

### 1. Last opp filer til Fox

```bash
# Fra din lokale maskin:
scp norgesgruppen_solution.zip fox:~/project/
scp NM_NGD_coco_dataset.zip fox:~/project/

# På Fox:
cd ~/project
unzip norgesgruppen_solution.zip
unzip NM_NGD_coco_dataset.zip -d data/
```

Sjekk at strukturen er:
```
~/project/
├── train.py
├── run.py
├── evaluate_local.py
├── prepare_submission.py
├── setup_fox.sh
├── slurm/
│   ├── train.slurm
│   └── evaluate.slurm
└── data/
    ├── images/
    │   ├── img_00001.jpg
    │   └── ...
    └── annotations.json
```

### 2. Sett opp miljø (én gang)

```bash
bash setup_fox.sh
```

Lager et virtuelt miljø med ultralytics som arver PyTorch fra Fox-modulene.

### 3. Tren modellen

```bash
mkdir -p logs
sbatch slurm/train.slurm
```

Følg med: `tail -f logs/train-<job_id>.out`

### 4. Evaluer lokalt

```bash
sbatch slurm/evaluate.slurm
```

Kjører `run.py` på val-settet og beregner estimert konkurranse-score.

### 5. Lag innlevering

```bash
source ~/project/venv/bin/activate
python prepare_submission.py
```

Last ned `submission.zip` og last opp på konkurranse-siden.

---

## Filstruktur

| Fil | Beskrivelse |
|-----|-------------|
| `train.py` | Konverterer COCO → YOLO, trener YOLOv8x |
| `run.py` | Inferens-script (kjøres av serveren) |
| `evaluate_local.py` | Lokal evaluering med estimert score |
| `prepare_submission.py` | Pakker zip for opplasting |
| `analyze_data.py` | Utforsk datasettet |
| `setup_fox.sh` | Setter opp venv på Fox |
| `slurm/train.slurm` | SLURM-jobb for trening |
| `slurm/evaluate.slurm` | SLURM-jobb for evaluering |

---

## Scoring

Konkurransen scorer: **70 % deteksjon** + **30 % klassifisering**

`evaluate_local.py` simulerer dette lokalt med:
- Deteksjon: recall @ IoU >= 0.5
- Klassifisering: andel korrekt kategori blant detekterte produkter

---

## Treningsparametere

Justér i toppen av `train.py`:

| Parameter | Standard | Raskere test |
|-----------|----------|-------------|
| `MODEL_SIZE` | `yolov8x` | `yolov8m` |
| `IMG_SIZE` | `1280` | `640` |
| `BATCH_SIZE` | `4` | `8` |
| `EPOCHS` | `100` | `50` |

Fox GPU-er har typisk 16-80 GB VRAM, så standardverdiene bør fungere.

---

## Mulige forbedringer

1. **Ensemble:** Kombiner YOLOv8x + RT-DETR
2. **Produktbilder:** Bruk referansebildene til en re-ranking classifier
3. **Tile-inferens:** Del store bilder i overlappende tiles
4. **Pseudo-labeling:** Kjør modellen på ulabellede bilder og tren videre
5. **WBF:** Weighted Boxes Fusion fra flere modeller
