#!/bin/bash
# ==============================================================
# NorgesGruppen Object Detection — Setup for Fox HPC
# ==============================================================
# Kjør dette EN gang for å sette opp miljøet:
#   bash setup_fox.sh
#
# Forutsetter at du har:
#   ~/project/              (prosjektmappe)
#   ~/project/data/         (utpakket NM_NGD_coco_dataset.zip)
#     ├── images/
#     └── annotations.json
# ==============================================================

set -e

echo "=== NorgesGruppen Setup for Fox ==="

# 1. Last moduler
echo "[1/4] Laster moduler..."
module purge
module use -a /fp/projects01/ec30/software/easybuild/modules/all/
module load nlpl-pytorch/2.6.0-foss-2024a-cuda-12.6.0-Python-3.12.3

# 2. Lag virtuelt miljø (arver PyTorch fra moduler)
VENV_DIR="$HOME/project/venv"
if [ -d "$VENV_DIR" ]; then
    echo "[2/4] Virtuelt miljø finnes allerede: $VENV_DIR"
else
    echo "[2/4] Lager virtuelt miljø..."
    python3 -m venv --system-site-packages "$VENV_DIR"
fi

# 3. Installer avhengigheter
echo "[3/4] Installerer pakker i venv..."
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install ultralytics>=8.1.0 pycocotools pyyaml opencv-python-headless --no-deps torchvision

# 4. Verifiser
echo "[4/4] Verifiserer installasjon og laster ned vekter..."
python3 -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA tilgjengelig: {torch.cuda.is_available()}')
from ultralytics import YOLO
print(f'  Ultralytics: OK')
YOLO('yolo11x.pt')
print(f'  yolo11x.pt lastet ned!')
print('  Alt er klart!')
"

echo ""
echo "=== Setup ferdig! ==="
echo "Neste steg:"
echo "  1. Pakk ut data:  cd ~/project && unzip NM_NGD_coco_dataset.zip -d data/"
echo "  2. Send treningsjobb:  sbatch slurm/train.slurm"
