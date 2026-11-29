from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch


def size_factors(counts, is_control, exclude=None):
    """DESeq2 'poscounts' median-of-ratios size factors against a control reference.

    The reference is each gene's geometric mean over control cells, computed
    as exp(sum(log x over x > 0) / n_controls), so zeros count toward the
    denominator. Each cell's factor is the median ratio x_ig / ref_g over
    genes with x_ig > 0 and ref_g > 0. Factors are scaled so the controls'
    geometric mean is 1. Returns log size factors, shape (n_cells,).
    """
    counts = sp.csr_matrix(counts, dtype=np.float64)
    n_genes = counts.shape[1]
    use = np.ones(n_genes, dtype=bool) if exclude is None else ~np.asarray(exclude)

    ctrl = counts[np.flatnonzero(is_control)]
    log_ctrl = ctrl.copy()
    log_ctrl.data = np.log(log_ctrl.data)
    log_ref = np.asarray(log_ctrl.sum(axis=0)).ravel() / ctrl.shape[0]
    has_ref = (np.asarray((ctrl > 0).sum(axis=0)).ravel() > 0) & use

    log_s = np.empty(counts.shape[0])
    for i in range(counts.shape[0]):
        start, end = counts.indptr[i], counts.indptr[i + 1]
        genes = counts.indices[start:end]
        values = counts.data[start:end]
        ok = has_ref[genes] & (values > 0)
        if not ok.any():
            raise ValueError(f"cell {i} has no positive counts on reference genes")
        log_s[i] = np.median(np.log(values[ok]) - log_ref[genes[ok]])
    return log_s - log_s[np.asarray(is_control)].mean()


def total_count_factors(counts, is_control, exclude=None):
    """Log total counts per cell over the non-excluded genes, scaled so the
    controls' geometric mean is 1. Returns log size factors, shape (n_cells,)."""
    counts = sp.csr_matrix(counts, dtype=np.float64)
    use = np.ones(counts.shape[1], dtype=bool) if exclude is None else ~np.asarray(exclude)
    total = np.asarray(counts[:, np.flatnonzero(use)].sum(axis=1)).ravel()
    if (total <= 0).any():
        raise ValueError("some cells have no counts on the non-excluded genes")
    log_s = np.log(total)
    return log_s - log_s[np.asarray(is_control)].mean()


SIZE_FACTORS = {"ratio": size_factors, "total": total_count_factors}


@dataclass
class GRNData:
    """Perturb-seq counts and design for the GRN model.

    counts:        (n_cells, n_genes) raw counts, dense float32
    log_s:         (n_cells,) log size factors (fixed offsets)
    pert:          (n_cells,) index into regulator_names of the knocked-down
                   TF, or -1 for controls
    strain:        (n_cells,) index into strain_names
    tf_gene_idx:   (n_regulators,) gene index of each TF's own gene, or -1
    exclude:       (n_genes,) genes left out of the likelihood entirely
    """

    counts: torch.Tensor
    log_s: torch.Tensor
    pert: torch.Tensor
    strain: torch.Tensor
    tf_gene_idx: torch.Tensor
    exclude: torch.Tensor
    gene_names: list
    regulator_names: list
    strain_names: list

    @property
    def n_cells(self):
        return self.counts.shape[0]

    @property
    def n_genes(self):
        return self.counts.shape[1]

    @property
    def n_regulators(self):
        return len(self.regulator_names)

    @property
    def is_control(self):
        return self.pert < 0

    def to(self, device):
        for name in ("counts", "log_s", "pert", "strain", "tf_gene_idx", "exclude"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def keep_mask(self, idx):
        """(len(idx), n_genes) bool mask of entries used in the likelihood.

        False for excluded genes and for each clone's own knocked-down gene,
        whose expression is set by CRISPRi rather than by the network.
        """
        pert = self.pert[idx]
        keep = (~self.exclude).unsqueeze(0).expand(len(pert), -1).clone()
        own = torch.where(pert >= 0, self.tf_gene_idx[pert.clamp(min=0)], -1)
        rows = torch.nonzero(own >= 0).squeeze(1)
        keep[rows, own[rows]] = False
        return keep

    def batch(self, idx):
        """Tensors (x, log_s, keep, pert, strain) for the cells `idx`."""
        return (
            self.counts[idx],
            self.log_s[idx],
            self.keep_mask(idx),
            self.pert[idx],
            self.strain[idx],
        )

    @classmethod
    def from_anndata(
        cls,
        adata,
        regulator_names,
        perturbation_key="target",
        control="nontargeting",
        layer="reads",
        strain_key="batch",
        exclude=("dcas9", "tetr"),
        drop_flagged=False,
        size_factor="ratio",
    ):
        """Build model inputs from an AnnData with raw counts in `layer`.

        Cells must be controls or knockdowns of a TF in `regulator_names`.
        `drop_flagged` removes cells with `cassette_mutation_flag`; it is off
        by default because flagged cells knock down their target as strongly
        as unflagged ones in adata_filt. `size_factor` is "ratio" (median of
        ratios, `size_factors`) or "total" (total counts, `total_count_factors`).
        """
        obs = adata.obs
        if drop_flagged:
            adata = adata[~obs["cassette_mutation_flag"].astype(bool).to_numpy()]
            obs = adata.obs
        gene_names = [str(g) for g in adata.var_names]
        regulator_names = [str(r) for r in regulator_names]
        gene_index = {g: i for i, g in enumerate(gene_names)}
        reg_index = {r: j for j, r in enumerate(regulator_names)}

        targets = obs[perturbation_key].astype(str).to_numpy()
        unknown = sorted(set(targets) - set(reg_index) - {control})
        if unknown:
            raise ValueError(f"cells target genes outside regulator_names: {unknown[:5]}")
        pert = np.array([reg_index.get(t, -1) for t in targets])
        is_control = targets == control

        strain_values = obs[strain_key].astype(str).to_numpy()
        strain_names = sorted(set(strain_values))
        strain = np.array([strain_names.index(s) for s in strain_values])

        excluded = np.isin(gene_names, list(exclude))
        counts = sp.csr_matrix(adata.layers[layer] if layer else adata.X)
        log_s = SIZE_FACTORS[size_factor](counts, is_control, exclude=excluded)
        tf_gene_idx = np.array([gene_index.get(r, -1) for r in regulator_names])

        return cls(
            counts=torch.as_tensor(counts.toarray(), dtype=torch.float32),
            log_s=torch.as_tensor(log_s, dtype=torch.float32),
            pert=torch.as_tensor(pert, dtype=torch.long),
            strain=torch.as_tensor(strain, dtype=torch.long),
            tf_gene_idx=torch.as_tensor(tf_gene_idx, dtype=torch.long),
            exclude=torch.as_tensor(excluded),
            gene_names=gene_names,
            regulator_names=regulator_names,
            strain_names=strain_names,
        )
