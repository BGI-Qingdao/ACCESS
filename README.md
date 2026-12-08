# ACCESS 2.3.0

ACCESS predicts enzyme commission (EC) numbers from protein structures. It combines ESMC-6B sequence embeddings, structural graphs, and Rosetta residue and pair energies. Version 2.3.0 uses self-contained **ACCESS v2.2 checkpoints** and includes updated confidence scoring and tabular output for PDB prediction.

## Installation

Run from the repository root on Linux. The environment below uses Python 3.10, PyTorch 2.5.1 and CUDA 11.8. Install the PyG extensions that match your PyTorch and CUDA versions.

```bash
conda env create -f environment_esmc.yml
conda activate ACCESS_ESMC_HF
python -m pip install torch-cluster torch-scatter -f https://data.pyg.org/whl/torch-2.5.0+cu118.html
python -m pip install --no-deps 'gvp @ git+https://github.com/drorlab/gvp-pytorch.git@316eea7cd6446dd928e5975634152ec3b28e65f5'
```

Install PyRosetta into the same environment for PDB feature generation. It is distributed separately under its own license. [PyRosetta downloads](https://www.pyrosetta.org/downloads)

## Predict from PDB files

Obtain the ACCESS v2.2 `best_model.pt` from the model maintainer. The checkpoint contains the model configuration, weights and EC label table. PDB inference also requires a local ESMC-6B directory with `config.json` and model weight files. [ESMC-6B model card](https://huggingface.co/biohub/ESMC-6B)

SHA-256 of the checkpoint used to verify this release is `42c74529dd6506bb37cf1b89c79f96024eb20ee48af9c41387a25fc2bea23603`.

Place Rosetta-annotated `.pdb` or `.pdb.gz` files in `pdb/`. The structures must contain residue energy tables and the global features expected by ACCESS. For raw structures, use RosettaScripts with the included [feature protocol](rosetta/features.xml).

```bash
bash inference/run_pdb_inference.sh \
  --pdb_dir pdb \
  --output_dir results/prediction \
  --model weights/best_model.pt \
  --esmc_model_dir weights/ESMC-6B \
  --num_gpus 1
```

See the [PDB inference guide](inference/README_pdb_inference.md) for batches, GPU settings and recovery, and the [result format](inference/RESULT_FORMAT.md) for TSV columns and conversion of existing results.

## Prepare features, train and predict

Provide a CSV with `protein_name` and `labels` columns. The name must match the PDB basename without `.pdb` or `.pdb.gz`. Use semicolons between EC labels and `0.-.-.-` for non-enzymes.

```bash
python data/data_prepare.py \
  --pdb_dir pdb/train --label_path labels.csv --processed_dir processed/train \
  --split_mode train_split --esmc_model_dir weights/ESMC-6B

torchrun --standalone --nproc_per_node=2 training/train_amp.py \
  --root_dir processed/train --resultFolder results/training --batch_size 32

python data/data_prepare.py \
  --pdb_dir pdb/predict --processed_dir processed/predict \
  --split_mode all_test --esmc_model_dir weights/ESMC-6B

python inference/inference.py \
  --root_dir processed/predict --resultFolder results/cached_prediction \
  --model weights/best_model.pt --batch_size 8
```

`train_split` groups by full label combination and allocates approximately 80% to train, 10% to validation and 10% to test. `all_test` also accepts unlabeled inputs. When several input directories or label CSVs are provided, separate paths with commas. The first match takes precedence.

The trainer saves its best validation-F1 checkpoint as `results/training/models/best_model.pt`. For optional sample weighting, supply `--weight_path labels_with_weights.csv` to training. The `weights` column takes one positive value per protein or a semicolon-separated value per EC label.

The cached prediction entry point writes `results/test_inference_pred.csv` and `results/test_top10_distances.csv` beneath `--resultFolder`. Add `--conf` to emit the cached workflow's distance-derived confidence score.

## Evaluation and attribution

Use `python analysis/evaluate_multilabel_f1.py --help` for multilabel F1 and `python analysis/evaluate_heldout_ec_frequency.py --help` for F1 grouped by EC and training frequency. The held-out audit accepts explicit paths to the frozen split labels and the matching checkpoint. The `analysis/` directory also contains modality and fusion-block attribution scripts.

## Tests

```bash
python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' python tests/smoke_train_predict.py
```

See the [MIT license](LICENSE). The original ACCESS implementation and project documentation are available on [the main branch](https://github.com/BGI-Qingdao/ACCESS/tree/main).
