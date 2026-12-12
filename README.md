# TRACE-EPI

**Topological Representation and Activity-Change Encoding for Essential Protein Identification**

TRACE-EPI is a multi-source deep learning framework for essential protein
identification. It explicitly organizes the multi-step structural behavior of
protein–protein interaction (PPI) networks (node degree combined with multi-step
lazy random-walk return probabilities) and the adjacent-change dynamics of gene
expression (expression level together with first-order temporal differences)
before deep encoding, and learns structure, temporal, and spatial
representations with dedicated encoders followed by feature-level fusion.

## Datasets

All datasets are public:

| Data | Source | Reference |
|---|---|---|
| PPI networks | DIP / Krogan / BioGRID | Xenarios et al. 2002; Krogan et al. 2006; Oughtred et al. 2019 |
| Essential protein labels | DEG, MIPS, SGD, SGDP | Zhang et al. 2009; Mewes et al. 2002; Cherry et al. 1998; Winzeler et al. 1999 |
| Gene expression | GEO GSE3431 (36 time points) | Tu et al. 2005 |
| Subcellular localization | COMPARTMENTS | Binder et al. 2014 |

## Requirements

Use Python 3.11 with NumPy, pandas, scikit-learn, PyTorch and PyTorch Geometric. The archived training environment used PyTorch 2.12.1, PyG 2.8.0, NumPy 2.4.4, pandas 3.0.3 and scikit-learn 1.9.0.

## Inputs
Prepare four UTF-8 CSV files in inputs/DIP/ (or inputs/Krogan/, inputs/BioGRID/). All files have a header. Use yeast systematic protein identifiers throughout.

- edges.csv: source,target; undirected PPI pairs from the corresponding DIP, Krogan or BioGRID network.
- expression.csv: first column protein ID, followed by 36 numeric GSE3431 expression levels in chronological order.
- localization.csv: first column protein ID, followed by the 1,024 normalized COMPARTMENTS localization features in a common column order.
- labels.csv: protein ID and a binary label; membership in the union of DEG, MIPS, SGD and SGDP is coded as 1 and remaining proteins as 0.

## Folds and preprocessing
Keep expression.csv in the original network-specific expression-table row order; localization and labels are aligned by protein ID to that order. The loader generates five stratified outer folds with shuffling and seed 42. It draws a stratified 20% validation subset from each outer training set using seeds 43–47 for folds 1–5, respectively. Fold membership depends on both the labels and the input row order. `trace_epi/data.py` aligns the protein identifiers and cleans the edges. The training entry point combines node degree with the return probabilities computed by `trace_epi/features.py` and fits feature standardization on training nodes within each fold. The temporal encoder pairs expression levels with adjacent signed differences.

## Run one fold
From the repository root:

    python -m trace_epi.train --data inputs --network DIP --fold 1 --seed 42 --device cpu

Choose fold 1–5, training seed 42–46, and cpu or cuda. The command prints the test metrics. [config.json](config.json) documents the formal settings shared across networks, including walk seed 20260714. Model layers and optimizer settings are defined in `trace_epi/model.py` and `trace_epi/train.py`. The single-run entry point seeds initialization explicitly for a standalone run; the original multi-run driver constructed its tabular encoders before resetting the seed in the training routine.

## Citation

To be added upon publication. Code: https://github.com/Cherry6675/TRACE-EPI
