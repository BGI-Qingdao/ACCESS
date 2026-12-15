# ACCESS 2.3.0

ACCESS predicts Enzyme Commission (EC) numbers from protein structures and ranks residues by their contribution to each prediction.

## Installation and usage

### 1. Web app

Run EC number predictions from protein structures in your browser. [Open the ACCESS web app](https://www.bgiocean.com/access/)

### 2. Conda installation

On Linux x86-64 with an NVIDIA GPU, install ACCESS and its dependencies in a new Conda environment.

```bash
conda create -n access --override-channels --strict-channel-priority \
  -c bgi-qd -c pytorch -c nvidia \
  -c https://west.rosettacommons.org/pyrosetta/conda/release \
  -c conda-forge bgi-qd::access=2.3.0
```

The first prediction downloads and caches the ACCESS checkpoint and ESMC-6B weights. The encoder takes about 25 GB of disk space. [Conda package guide](conda/README.md)

### 3. Install from GitHub source

Download and extract the source archive from the `release` branch. Use Linux x86-64 with an NVIDIA GPU and run the commands below from the extracted directory. [Download the GitHub source archive](https://github.com/BGI-Qingdao/ACCESS/archive/refs/heads/release.zip)

```bash
conda env create -f environment.yml
conda activate ACCESS_ESMC_HF
python -m pip install torch-cluster torch-scatter -f https://data.pyg.org/whl/torch-2.5.0+cu118.html
python -m pip install --no-deps 'gvp @ git+https://github.com/drorlab/gvp-pytorch.git@316eea7cd6446dd928e5975634152ec3b28e65f5'
python -m pip install pyrosetta --find-links https://west.rosettacommons.org/pyrosetta/quarterly/release
```

Download the ACCESS checkpoint and the ESMC-6B encoder files. The encoder takes about 25 GB of disk space. [ACCESS release](https://github.com/BGI-Qingdao/ACCESS/releases/tag/v2.3.0) · [ESMC-6B model card](https://huggingface.co/biohub/ESMC-6B) · [PyRosetta downloads](https://www.pyrosetta.org/downloads)

```bash
mkdir -p weights
curl -fL https://github.com/BGI-Qingdao/ACCESS/releases/download/v2.3.0/best_model.pt -o weights/best_model.pt
python -c 'from huggingface_hub import snapshot_download; snapshot_download("biohub/ESMC-6B", local_dir="weights/ESMC-6B", allow_patterns=["config.json", "*.safetensors"])'
```

## Inference

Place your `.pdb` or `.pdb.gz` files in `pdb/`. Use one protein structure per file with standard amino acids and complete backbone coordinates. ACCESS calculates Rosetta features and sequence embeddings and then runs prediction.

With the Conda package, run the following command.

```bash
conda run -n access access-predict --pdb_dir pdb --output_dir results/prediction
```

From a source checkout, run the following command.

```bash
bash inference/run_pdb_inference.sh --pdb_dir pdb --output_dir results/prediction
```

`results/prediction/predictions.tsv` contains EC labels, confidence scores and ranked residue positions. See [inference options](inference/README_pdb_inference.md) and the [output format](inference/RESULT_FORMAT.md).

## Training

Place the training PDB files in `pdb/train/` and provide a `labels.csv` with columns `protein_name,labels`. Use the PDB basename for `protein_name`, semicolons between EC labels, and `0.-.-.-` for non-enzymes.

With the Conda package, run these commands.

```bash
conda run -n access access-prepare --pdb_dir pdb/train --label_path labels.csv --processed_dir processed/train
conda run -n access access-train --root_dir processed/train --resultFolder results/training
```

From a source checkout, run these commands.

```bash
python data/data_prepare.py \
  --pdb_dir pdb/train --label_path labels.csv --processed_dir processed/train

torchrun --standalone --nproc_per_node=1 training/train_amp.py \
  --root_dir processed/train --resultFolder results/training --batch_size 32
```

The trainer saves the checkpoint with the best validation F1 to `results/training/models/best_model.pt`. Pass this path with `--model` to use it for inference.

## Zenodo archive and citation

Zenodo hosts the ACCESS 2.3.0 source archive (`ACCESS-release.zip`). Use its DOI when citing this version. [Zenodo DOI 10.5281/zenodo.25185874](https://doi.org/10.5281/zenodo.25185874)
