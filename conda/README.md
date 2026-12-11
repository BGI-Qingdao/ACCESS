# Conda installation

ACCESS 2.3.0 targets Linux x86-64 with an NVIDIA GPU. The Conda package includes the command-line tools, Rosetta protocol and EC frequency table. Built with ESM.

## Install

Create a new environment with `bgi-qd/access`:

```bash
conda create -n access --override-channels --strict-channel-priority \
  -c bgi-qd -c pytorch -c nvidia \
  -c https://west.rosettacommons.org/pyrosetta/conda/release \
  -c conda-forge access=2.3.0
```

If you reuse an environment with the earlier `access-ec` package, remove it before installing `access` so the two packages do not share command entry points.

For installation from a portable lock file, extract the ACCESS Conda channel archive. Run its installer to create an environment with ACCESS, GVP, the PyG extensions and PyRosetta. The installer uses a lock file so Conda can download and install the exact builds directly.

```bash
bash conda-channel/install.sh
```

The first prediction downloads the ACCESS weights and about 25 GB of ESMC-6B files into `${XDG_CACHE_HOME:-$HOME/.cache}/access-ec`. Use `--model` and `--esmc_model_dir` to point to existing weights. PyRosetta is provided under its own license. [PyRosetta downloads](https://www.pyrosetta.org/downloads)

## Predict or train

```bash
conda run -n access --no-capture-output access-predict --pdb_dir pdb --output_dir results/prediction
conda run -n access --no-capture-output access-prepare --pdb_dir pdb/train --label_path labels.csv --processed_dir processed/train
conda run -n access --no-capture-output access-train --root_dir processed/train --resultFolder results/training
```

## Build the channel

Install `rattler-build` and `pixi` in a build environment and run `bash conda/build.sh` from this checkout. The packages, lock file and installer are written to `results/conda-channel/` by default. Pass an output directory as the first argument to build the channel elsewhere.
