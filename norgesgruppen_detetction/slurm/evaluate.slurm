#!/bin/bash
# ==============================================================
# NorgesGruppen — SLURM evalueringsjobb
# ==============================================================
# Kjører run.py på val-settet og evaluerer mAP lokalt.
# Bruk:  sbatch slurm/evaluate.slurm
# ==============================================================

#SBATCH --job-name=ng-eval
#SBATCH --account=ec403
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/eval-%j.out

set -o errexit
set -o nounset

module purge
module use -a /fp/projects01/ec30/software/easybuild/modules/all/
module load nlpl-pytorch/2.6.0-foss-2024a-cuda-12.6.0-Python-3.12.3
module load nlpl-torch-audio-vision/2.6.0-foss-2024a-Python-3.12.3

source "$HOME/project/venv/bin/activate"
mkdir -p logs

cd "$HOME/project"

echo "=== Kjører inferens på val-sett ==="
python3 run.py --input data/images --output predictions.json

echo "=== Evaluering ferdig ==="
