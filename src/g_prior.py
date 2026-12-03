"""Signed RegulonDB directions for the G prior, and the held-out edge split.

The G prior (GRN.prior_G) pushes G_jg towards the annotated sign of known
edges: sum over prior pairs of relu(margin - sign_jg * G_jg)^2. Only edges
with a sign (function +1 / -1) can enter the prior; dual edges (0) never do.

With g_prior="split" the signed edges of every TF are divided into prior /
validation / test sets (split_signed_edges), so the fitted network can be
scored on edges the prior never saw (src/evaluate_edges.py, holdout scope).
The split depends only on the network file, the gene / TF order and the seed,
so any model, with or without a prior, can be scored on the same test edges.

The negative penalty (GRN.penalty_off_G with an "off" mask) is the other half
of the prior: it shrinks G_jg towards 0 on pairs the network does not list.
The unannotated pairs of every TF are split like the edges (split_negatives):
10% validation negatives, 10% test negatives, and the rest ("off") is
penalized. Held-out negatives and held-out edges are both unpenalized, so the
validation_np / test_np scopes of src/evaluate_edges.py compare edges and
negatives that the fit treated the same way.
"""

import numpy as np
import pandas as pd
import torch

G_PRIOR_MODES = ("none", "all", "split")


def signed_network(path, gene_names, regulator_names):
    """TFs x genes float tensor: +1 activation, -1 repression, 0 no edge or dual."""
    edges = pd.read_csv(path)
    if not {"regulator", "target", "function"}.issubset(edges.columns):
        raise ValueError("network must contain regulator, target and function columns")
    if not edges["function"].isin([-1, 0, 1]).all():
        raise ValueError("network functions must be -1, 0 or 1")
    if edges.duplicated(["regulator", "target"]).any():
        raise ValueError("duplicate regulator-target pairs need explicit resolution")
    genes = {g: i for i, g in enumerate(gene_names)}
    regulators = {r: j for j, r in enumerate(regulator_names)}
    signs = torch.zeros(len(regulators), len(genes))
    for r, g, sign in edges[["regulator", "target", "function"]].itertuples(index=False, name=None):
        if r in regulators and g in genes:
            signs[regulators[r], genes[g]] = sign
    return signs


def network_pairs(path, gene_names, regulator_names):
    """TFs x genes bool: True where the network lists the pair (any function)."""
    edges = pd.read_csv(path)
    genes = {g: i for i, g in enumerate(gene_names)}
    regulators = {r: j for j, r in enumerate(regulator_names)}
    known = torch.zeros(len(regulators), len(genes), dtype=torch.bool)
    for r, g in edges[["regulator", "target"]].itertuples(index=False, name=None):
        if r in regulators and g in genes:
            known[regulators[r], genes[g]] = True
    return known


def split_signed_edges(signs, seed=42):
    """Split each TF's signed edges into prior, validation and test masks (TFs x genes).

    A TF with n >= 3 signed edges gives round(0.2 n) (at least 1) to validation
    and to test and keeps at least one in the prior; a TF with 2 edges keeps one
    and gives the other to validation or test at random; a TF with 1 edge keeps
    it in the prior.
    """
    rng = np.random.default_rng(seed)
    prior = torch.zeros_like(signs, dtype=torch.bool)
    validation = torch.zeros_like(prior)
    test = torch.zeros_like(prior)
    for j in range(signs.shape[0]):
        genes = np.flatnonzero(signs[j].numpy() != 0)
        rng.shuffle(genes)
        n = len(genes)
        if n >= 3:
            n_val = max(1, round(n * 0.2))
            n_test = max(1, round(n * 0.2))
            if n_val + n_test >= n:
                n_test = n - n_val - 1
        elif n == 2:
            n_val = int(rng.integers(2))
            n_test = 1 - n_val
        else:
            n_val = n_test = 0
        validation[j, genes[:n_val]] = True
        test[j, genes[n_val:n_val + n_test]] = True
        prior[j, genes[n_val + n_test:]] = True
    return prior, validation, test


def split_negatives(known, fraction=0.1, seed=42):
    """Split each TF's unannotated pairs (known False) into validation / test
    negatives, `fraction` each; the rest is returned as the penalized set."""
    rng = np.random.default_rng([seed, 1])  # independent of the edge split's stream
    validation = torch.zeros_like(known)
    test = torch.zeros_like(known)
    for j in range(known.shape[0]):
        genes = np.flatnonzero(~known[j].numpy())
        rng.shuffle(genes)
        n = round(len(genes) * fraction)
        validation[j, genes[:n]] = True
        test[j, genes[n:2 * n]] = True
    return validation, test, ~known & ~validation & ~test


def prior_edges(network_csv, gene_names, regulator_names, mode, split_seed=42, neg_fraction=0.1):
    """Directions for GRN(directions=...) and the edge sets, all TFs x genes.

    mode "none": no prior (directions None); "all": every signed edge;
    "split": the prior part of split_signed_edges. validation / test are empty
    unless mode is "split". neg_validation / neg_test are the held-out
    negatives and "off" the penalized negatives (split_negatives), for any mode.
    """
    if mode not in G_PRIOR_MODES:
        raise ValueError(f"mode must be one of {G_PRIOR_MODES}")
    signs = signed_network(network_csv, gene_names, regulator_names)
    empty = torch.zeros_like(signs, dtype=torch.bool)
    if mode == "split":
        prior, validation, test = split_signed_edges(signs, split_seed)
    else:
        prior = signs != 0 if mode == "all" else empty
        validation = test = empty
    known = network_pairs(network_csv, gene_names, regulator_names)
    neg_validation, neg_test, off = split_negatives(known, neg_fraction, split_seed)
    return {
        "directions": None if mode == "none" else signs * prior,
        "signs": signs, "prior": prior, "validation": validation, "test": test,
        "neg_validation": neg_validation, "neg_test": neg_test, "off": off,
    }
