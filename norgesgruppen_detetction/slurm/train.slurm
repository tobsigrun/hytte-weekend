#!/bin/bash
# ==============================================================
# NorgesGruppen — SLURM treningsjobb for Fox
# ==============================================================
# Bruk:  sbatch slurm/train.slurm
# ==============================================================

#SBATCH --job-name=5550
#SBATCH --account=ec403
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/train-%j.out

set -o errexit
set -o nounset

# ─── Moduler ───────────────────────────────────────────────────
module purge
module use -a /fp/projects01/ec30/software/easybuild/modules/all/
module load nlpl-pytorch/2.6.0-foss-2024a-cuda-12.6.0-Python-3.12.3
module load nlpl-torch-audio-vision/2.6.0-foss-2024a-Python-3.12.3


# ─── Virtuelt miljø ───────────────────────────────────────────
source "$HOME/project/venv/bin/activate"

# ─── Loggmappe ────────────────────────────────────────────────
mkdir -p logs

# ─── Naviger til prosjekt ─────────────────────────────────────
cd "$HOME/project"

# ─── Vis GPU-info ─────────────────────────────────────────────
echo "=== GPU Info ==="
nvidia-smi
echo ""

# ─── Kjør trening ─────────────────────────────────────────────
echo "=== Starter trening ==="
python3 train.py

echo "=== Trening ferdig ==="
