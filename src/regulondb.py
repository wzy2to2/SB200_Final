"""Load and map a preprocessed RegulonDB network.

The network CSV contains one regulator and target name per row. Gene aliases
are resolved with the RegulonDB GeneProductAllIdentifiersSet table.
"""

import numpy as np
import pandas as pd

REGULATOR_TYPES = {"tf", "sigma", "srna", "ppgpp"}
CONFIDENCE_LEVELS = {"W", "S", "C"}


def read_tsv(path):
    """RegulonDB tables: '#' comment header, columns named like '1)regulatorId'."""
    df = pd.read_csv(path, sep="\t", comment="#")
    df.columns = df.columns.str.replace(r"^\d+\)", "", regex=True).str.strip()
    return df


def synonym_map(synonyms_tsv, gene_names):
    """Map every lowercased gene name or synonym to a name in `gene_names`."""
    df = read_tsv(synonyms_tsv)
    gene_names = set(gene_names)
    out = {}
    for name, synonyms in zip(df["geneName"].str.lower(), df["geneSynonyms"].fillna("")):
        aliases = [name] + [s.strip().lower() for s in synonyms.split(",") if s.strip()]
        matches = sorted(a for a in aliases if a in gene_names)
        if matches:
            for a in aliases:
                out.setdefault(a, matches[0])
    for g in gene_names:
        out[g] = g
    return out


def filter_confidence_levels(network, confidence_levels):
    """Keep network rows whose confidence level is one of the requested levels."""
    if isinstance(confidence_levels, str):
        confidence_levels = {confidence_levels}
    else:
        confidence_levels = set(confidence_levels)
    invalid = confidence_levels - CONFIDENCE_LEVELS
    if invalid:
        raise ValueError(f"confidence_levels must contain only {sorted(CONFIDENCE_LEVELS)}")
    levels = network["confidenceLevel"].fillna("").str.strip()
    return network.loc[levels.isin(confidence_levels)]


def filter_regulator_type(network, regulator_type):
    """Keep rows whose `type` matches one or more requested regulator types."""
    if isinstance(regulator_type, str):
        regulator_types = {regulator_type.strip().lower()}
    else:
        regulator_types = {value.strip().lower() for value in regulator_type}
    invalid = regulator_types - REGULATOR_TYPES
    if invalid:
        raise ValueError(f"regulator_type must contain only {sorted(REGULATOR_TYPES)}")
    types = network["type"].fillna("").astype(str).str.strip().str.lower()
    return network.loc[types.isin(regulator_types)]


def load_edges(
    network_csv,
    synonyms_tsv,
    gene_names,
    regulator_type,
    confidence_levels=("W", "S", "C"),
    drop_self_edges=True,
):
    """Read, filter, and map a preprocessed RegulonDB network CSV.

    Filter by `regulator_type` and `confidence_levels` before mapping names.
    Names and `gene_names` are stripped and lowercased. RegulonDB gene names
    and synonyms are mapped to names in `gene_names`; rows with an unmapped
    regulator or target are dropped. `drop_self_edges` removes mapped edges
    whose regulator and target are the same gene.

    Returns columns `regulator`, `target`, `regulator_type`, and `function`,
    where function is -1 for repression, 1 for activation, and 0 for dual.
    """
    df = pd.read_csv(network_csv)
    df = filter_regulator_type(df, regulator_type)
    df = filter_confidence_levels(df, confidence_levels)

    gene_names = pd.Index(gene_names).astype(str).str.strip().str.lower()
    if gene_names.has_duplicates:
        raise ValueError("gene_names contains duplicates after lowercasing")
    to_data = synonym_map(synonyms_tsv, gene_names)
    regulator_names = (
        df["RegulatorGeneName"].astype("string").str.strip().str.lower()
    )
    target_names = (
        df["regulatedGeneName"].astype("string").str.strip().str.lower()
    )
    edges = pd.DataFrame(
        {
            "regulator": regulator_names,
            "target": target_names,
            "regulator_type": (
                df["type"].astype("string").str.strip().str.lower()
            ),
            "function": df["function"].fillna("").astype(str).str.strip().map(
                {"-": -1, "+": 1, "-+": 0}
            ).fillna(0),
        },
        index=df.index,
    )
    edges["regulator"] = edges["regulator"].map(to_data)
    edges["target"] = edges["target"].map(to_data)
    edges = edges.dropna(subset=["regulator", "target"])
    if drop_self_edges:
        edges = edges.loc[edges["regulator"] != edges["target"]]
    return edges.drop_duplicates().reset_index(drop=True)


def edge_matrix(edges, gene_names, regulator_names):
    """Build a ground-truth edge matrix for model evaluation.

    The output has shape (n_genes, n_regulators). It uses NaN for no edge,
    +1 for activation, -1 for repression, and 0 for dual or unspecified
    function.
    """
    gene_idx = {g: i for i, g in enumerate(gene_names)}
    reg_idx = {r: k for k, r in enumerate(regulator_names)}
    A = np.full((len(gene_names), len(regulator_names)), np.nan)
    for r, t, function in zip(edges["regulator"], edges["target"], edges["function"]):
        if r in reg_idx and t in gene_idx:
            A[gene_idx[t], reg_idx[r]] = function
    return A