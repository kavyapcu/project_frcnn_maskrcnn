#!/bin/bash
# Submit from the directory that contains scripts/ and data/ (e.g. repo root after clone).
#SBATCH --job-name=maskrcnn_coco
#SBATCH --output=logs/maskrcnn_%j.out
#SBATCH --error=logs/maskrcnn_%j.err
#SBATCH --time=24:00:00
#SBATCH -p gpua30q
# #SBATCH -p gpul40q
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

cd "${SLURM_SUBMIT_DIR}" || exit 1
mkdir -p logs

module load cuda/12.3
source ~/.bashrc
conda activate maskrcnn

echo "Python: $(which python)"
python --version
nvidia-smi

python scripts/train_maskrcnn.py \
  --data_root data/coco_subset \
  --epochs 10 \
  --batch_size 2 \
  --lr 0.001 \
  --num_workers 2 \
  --output_dir outputs/maskrcnn
