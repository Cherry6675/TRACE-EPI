from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

@dataclass
class DatasetBundle:
    name: str
    fold: int
    protein_ids: list[str]
    gene: np.ndarray
    localization: np.ndarray
    labels: np.ndarray
    undirected_edges: np.ndarray
    edge_index: np.ndarray
    split: Tuple[np.ndarray, np.ndarray, np.ndarray]


def make_split(labels, fold, split_seed, validation_seeds):
    splitter = StratifiedKFold(n_splits=len(validation_seeds), shuffle=True, random_state=split_seed)
    if not 1 <= fold <= splitter.n_splits:
        raise ValueError("Fold number outside the configured range")
    outer, test = list(splitter.split(np.arange(len(labels)), labels))[fold - 1]
    train, validation = train_test_split(
        outer, test_size=0.2, stratify=labels[outer], random_state=validation_seeds[fold - 1]
    )
    return train, validation, test


def load_inputs(folder, network, fold, split_seed, validation_seeds):
    source = Path(folder) / network

    def read_table(name):
        frame = pd.read_csv(source / name, index_col=0)
        frame.index = frame.index.astype(str)
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate protein identifiers in {name}")
        return frame

    expression = read_table("expression.csv")
    ids = expression.index.tolist()
    gene = expression.to_numpy(dtype=np.float32)
    loc = read_table("localization.csv").loc[ids].to_numpy(dtype=np.float32)
    labels = read_table("labels.csv").loc[ids].to_numpy(dtype=np.int64).reshape(-1)
    index = {protein: i for i, protein in enumerate(ids)}
    interactions = pd.read_csv(source / "edges.csv", dtype=str)
    pairs = set()
    for left, right in interactions[["source", "target"]].itertuples(index=False, name=None):
        if left in index and right in index and left != right:
            pairs.add(tuple(sorted((index[left], index[right]))))
    edges = np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    directed = np.concatenate([edges, edges[:, ::-1]]).T
    split = make_split(labels, fold, split_seed, validation_seeds)
    return DatasetBundle(network, fold, ids, gene, loc, labels, edges, directed, split)
