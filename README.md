# COCO subset — Faster R-CNN & Mask R-CNN

**Needs:** Python 3.10, PyTorch, torchvision, `pycocotools`, `pillow`, `matplotlib`, `tqdm`. Put `data/coco_subset/` next to `scripts/` (or change `--data_root`).

**Subset** (full COCO 2017 unpacked at `path/to/coco`):

```bash
python scripts/build_coco_subset.py --coco_root path/to/coco --out_root data/coco_subset --train_size 3000 --val_size 500 --seed 42
```

**Train** (run from this folder):

```bash
python scripts/train_frcnn.py --data_root data/coco_subset --output_dir outputs/frcnn
python scripts/train_maskrcnn.py --data_root data/coco_subset --output_dir outputs/maskrcnn
```

**Slurm:** `mkdir -p logs` then `sbatch run_frcnn.slurm` / `sbatch run_maskrcnn.slurm` (edit partition and `conda` in the `.slurm` files if needed).

Other scripts in `scripts/` are optional (figures, RPN recall, table export). Do not commit COCO zips or large `*.pt` files.
