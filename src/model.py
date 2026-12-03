import torch
from torch import nn

ACTIVITIES = ("scalar", "free", "kd_zero", "baseline")


def nb_log_prob(x, log_mu, log_theta):
    """Negative binomial log-pmf with mean exp(log_mu) and inverse dispersion
    exp(log_theta) (theta = 1 / alpha, Var = mu + alpha mu^2)."""
    theta = log_theta.exp()
    log_theta_mu = torch.logaddexp(log_theta, log_mu)
    return (
        torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1)
        + theta * (log_theta - log_theta_mu)
        + x * (log_mu - log_theta_mu)
    )


def project_simplex_rows(v):
    """Euclidean projection of each row of v onto the probability simplex
    (Duchi et al. 2008)."""
    k = v.shape[1]
    u, _ = torch.sort(v, dim=1, descending=True)
    css = u.cumsum(dim=1) - 1.0
    ind = torch.arange(1, k + 1, device=v.device, dtype=v.dtype)
    cond = (u - css / ind) > 0
    rho = k - 1 - cond.flip(dims=[1]).int().argmax(dim=1)
    theta = css.gather(1, rho.unsqueeze(1)) / (rho + 1).to(v.dtype).unsqueeze(1)
    return (v - theta).clamp(min=0.0)


class GRN(nn.Module):
    """Sigma-factor NMF x TF log-linear negative binomial model.

        mu_ig = s_i * (sum_k W_ik P_kg) * exp(sum_j A_ij G_jg) * exp(beta_{b(i) g})

    A_ij = a_j, except 0 for the TF knocked down in clone i (kappa_j = 1).
    Constraints, enforced by `project_()` after each optimizer step:
    W >= 0 with rows summing to 1, P >= 0, a >= 0, ||G_j||_2 = 1.

    P is stored as P_tilde with P = P_tilde * P_scale, where P_scale is a fixed
    positive per-gene constant. This only preconditions the optimizer: P >= 0
    if and only if P_tilde >= 0, and P_kg / sum_k P_kg is unchanged.

    n_sigma=1 with no sigma_sets gives the TF-only model (W == 1).

    cell_group (optional, n_cells long) makes cells share rows of W: W then has
    one row per group (e.g. per perturbation) instead of one per cell.
    group_offset (optional, n_groups x n_genes, needs cell_group) is a fixed
    term added to log mu for every cell of a group, e.g. shared programs fitted
    beforehand.

    depth_slope=True adds a per-gene slope gamma_g on the log size factor,
    log mu_ig += gamma_g log s_i, so a gene's counts may scale faster or slower
    than sequencing depth (log s is centred on the controls, so P keeps its
    meaning as the control-cell level).

    activity chooses the TF activity matrix A (cells x TFs); `pert` (per-cell
    knocked-down TF, -1 for controls) is needed for every choice but "scalar":
      scalar    A_ij = a_j, 0 for the knocked-down TF (the original model)
      free      A_ij >= 0, one free value per cell and TF
      kd_zero   as free, with A_ij = 0 for the knocked-down TF
      baseline  A_ij = a_j + delta_ij >= 0, 0 for the knocked-down TF;
                prior_activity() = mean of delta^2 over the other entries
    TFs without knockdown cells (a_mask False) have A = 0 in every mode.

    directions (optional, TFs x genes in {-1, 0, 1}) adds the signed G prior
    prior_G() = sum over signed pairs of relu(margin - sign * G_jg)^2.

    off_mask (optional, TFs x genes bool) adds the off-prior penalty
    penalty_off_G() = sum over masked pairs of |G_jg| (off_norm "l1") or
    G_jg^2 ("l2"), which pushes G towards 0 on pairs the network does not
    support. With ||G_j|| = 1 a penalty on G cannot shrink G_j, only move its
    mass: l2 equals 1 - (squared mass of G_j on the unmasked pairs), and l1 is
    smallest when G_j has a single non-zero entry, so it collapses G_j.
    off_target="W" penalizes the edge weight W_jg = a_j G_jg instead (scalar
    activity only): a plain lasso / ridge on W, with the scale a_j free to shrink.
    """

    def __init__(
        self,
        n_cells,
        n_genes,
        n_regulators,
        n_strains,
        log_alpha,
        P_scale,
        P_tilde_init,
        sigma_sets=None,
        batch_offset=True,
        a_init=0.1,
        a_mask=None,
        p_floor=1e-6,
        eps=1e-8,
        seed=0,
        cell_group=None,
        group_offset=None,
        depth_slope=False,
        guide=None,
        guide_tf=None,
        guide_seen=None,
        activity="scalar",
        pert=None,
        directions=None,
        margin=0.0,
        off_mask=None,
        off_norm="l1",
        off_target="G",
    ):
        super().__init__()
        if activity not in ACTIVITIES:
            raise ValueError(f"activity must be one of {ACTIVITIES}")
        if activity != "scalar" and (pert is None or len(pert) != n_cells):
            raise ValueError("cell-level activity needs pert, one entry per cell")
        if activity != "scalar" and guide is not None:
            raise ValueError("per-guide kappa applies only to activity='scalar'")
        if not (margin >= 0 and margin < float("inf")):
            raise ValueError("margin must be finite and nonnegative")
        n_sigma = P_tilde_init.shape[0]
        generator = torch.Generator().manual_seed(seed)
        self._seed = seed
        G = torch.randn(n_regulators, n_genes, generator=generator)
        G = G / G.norm(dim=1, keepdim=True)

        n_rows = n_cells if cell_group is None else int(cell_group.max()) + 1
        self.W = nn.Parameter(torch.full((n_rows, n_sigma), 1.0 / n_sigma))
        self.P = nn.Parameter(P_tilde_init.clone().float())
        self.a = nn.Parameter(torch.full((n_regulators,), float(a_init)))
        self.G = nn.Parameter(G)
        self.beta = (
            nn.Parameter(torch.zeros(n_strains, n_genes)) if batch_offset else None
        )
        self.gamma = nn.Parameter(torch.zeros(n_genes)) if depth_slope else None
        # Per-guide knockdown strength kappa (mean 1 over each TF's guides): a cell
        # with guide u for TF j has its TF effect scaled to kappa_u * a_j G_jg.
        assert (guide is None) == (guide_tf is None), "guide and guide_tf go together"
        self.kappa = None if guide is None else nn.Parameter(torch.ones(len(guide_tf)))
        self.register_buffer("guide", None if guide is None else guide.long())
        self.register_buffer("guide_tf", None if guide_tf is None else guide_tf.long())
        # guides with training cells; the others keep kappa = 1 (None = all guides)
        self.register_buffer("guide_seen", None if guide_seen is None else guide_seen.bool())
        if sigma_sets is None:
            sigma_sets = torch.zeros(n_sigma, n_genes, dtype=torch.bool)
        if a_mask is None:
            a_mask = torch.ones(n_regulators, dtype=torch.bool)
        self.register_buffer("P_scale", P_scale.float())
        self.register_buffer("log_theta", -log_alpha.float())
        self.register_buffer("sigma_sets", sigma_sets.bool())
        self.register_buffer("a_mask", a_mask.bool())
        assert group_offset is None or cell_group is not None, "group_offset needs cell_group"
        # None buffers are left out of the state_dict, so older checkpoints still load
        self.register_buffer("cell_group", None if cell_group is None else cell_group.long())
        self.register_buffer("group_offset", None if group_offset is None else group_offset.float())
        self.p_floor = p_floor
        self.eps = eps
        self.activity = activity
        self.margin = float(margin)
        if directions is not None:
            directions = torch.as_tensor(directions).float()
            if directions.shape != G.shape or not torch.isin(directions, torch.tensor([-1.0, 0.0, 1.0])).all():
                raise ValueError("directions must be TFs x genes with values -1, 0, 1")
        self.register_buffer("directions", directions)
        if off_norm not in ("l1", "l2"):
            raise ValueError("off_norm must be 'l1' or 'l2'")
        if off_target not in ("G", "W") or (off_target == "W" and activity != "scalar"):
            raise ValueError("off_target must be 'G', or 'W' with activity='scalar'")
        self.off_target = off_target
        if off_mask is not None:
            off_mask = torch.as_tensor(off_mask).bool()
            if off_mask.shape != G.shape:
                raise ValueError("off_mask must be TFs x genes")
        self.off_norm = off_norm
        self.register_buffer("off_mask", off_mask)
        self.register_buffer("perturbations", None if pert is None else torch.as_tensor(pert).long().cpu())
        self.A = self.delta = None
        if activity in ("free", "kd_zero"):
            self.A = nn.Parameter(torch.zeros(n_cells, n_regulators))
            self.reset_activity_(True)
        elif activity == "baseline":
            self.delta = nn.Parameter(torch.zeros(n_cells, n_regulators))
        with torch.no_grad():
            self.a.mul_(self.a_mask)
        if activity != "scalar":
            self.project_()

    @property
    def n_sigma(self):
        return self.P.shape[0]

    def loadings(self):
        """Sigma-factor loadings P' (K x genes) on the count scale, in control
        cells (all TFs at baseline activity). The proposal's P is
        P' * exp(-sum_j a_j G_jg)."""
        return self.P * self.P_scale

    def _kd_entries(self):
        """(rows, TFs) of every knockdown cell's own TF entry in A."""
        rows = torch.nonzero(self.perturbations >= 0).flatten()
        return rows, self.perturbations[rows]

    def activities(self, idx=None):
        """Cell-level activity matrix A (cells x TFs) for rows idx (all cells if None)."""
        if self.activity == "scalar":
            raise ValueError("activity='scalar' has no cell-level activity matrix")
        if self.A is not None:
            out = self.A
        else:
            out = (self.a.unsqueeze(0) + self.delta) * self.a_mask
            rows, tfs = self._kd_entries()
            mask = torch.ones_like(out)
            mask[rows, tfs] = 0
            out = out * mask
        return out if idx is None else out[idx]

    def prior_activity(self, idx=None):
        """Mean squared deviation delta over rows idx, leaving out knockdown
        entries (activity='baseline'; 0 otherwise)."""
        if self.delta is None:
            return self.a.new_zeros(())
        keep = self.a_mask.unsqueeze(0).expand_as(self.delta).clone()
        rows, tfs = self._kd_entries()
        keep[rows, tfs] = False
        if idx is not None:
            keep = keep[idx]
        delta = self.delta if idx is None else self.delta[idx]
        return delta[keep].square().mean() if keep.any() else self.a.new_zeros(())

    def prior_G(self):
        """sum over signed prior pairs of relu(margin - sign * G)^2 (0 without directions)."""
        if self.directions is None:
            return self.G.new_zeros(())
        signed = self.directions != 0
        return torch.relu(self.margin - self.directions[signed] * self.G[signed]).square().sum()

    def penalty_off_G(self):
        """sum over off_mask pairs of |X| (l1) or X^2 (l2), X = G or W = a G
        (off_target); 0 without off_mask."""
        if self.off_mask is None:
            return self.G.new_zeros(())
        X = self.G if self.off_target == "G" else (self.a * self.a_mask).unsqueeze(1) * self.G
        off = X[self.off_mask]
        return off.abs().sum() if self.off_norm == "l1" else off.square().sum()

    @torch.no_grad()
    def reset_activity_(self, on):
        """on=False: switch the TF term off (A = 0). on=True: start it if it is
        off (scalar a = 0.1; free/kd_zero A = 0.1 + U(0, 0.02); baseline a = 0.1)."""
        if not on:
            self.a.zero_()
            for p in (self.A, self.delta):
                if p is not None:
                    p.zero_()
            return
        if self.A is not None:
            if self.A.max().item() == 0:
                generator = torch.Generator().manual_seed(self._seed + 1)
                self.A.copy_(0.1 + 0.02 * torch.rand(self.A.shape, generator=generator))
                self.project_()
        elif self.a.max().item() == 0:
            self.a.fill_(0.1).mul_(self.a_mask)
            if self.delta is not None:
                self.project_()

    def log_mu(self, idx, log_s, pert, strain):
        rows = idx if self.cell_group is None else self.cell_group[idx]
        WP = self.W[rows] @ self.loadings()
        out = log_s.unsqueeze(1) + torch.log(WP + self.eps)
        if self.gamma is not None:
            out = out + log_s.unsqueeze(1) * self.gamma
        if self.activity != "scalar":
            out = out + self.activities(idx) @ self.G
            if self.beta is not None:
                out = out + self.beta[strain]
            if self.group_offset is not None:
                out = out + self.group_offset[rows]
            return out
        # sum_j A_ij G_jg = sum_j a_j G_jg - a_j* G_j*g for the knocked-down TF j*.
        # The first term is the same in every cell, so it is folded into P:
        # P'_kg = P_kg exp(sum_j a_j G_jg) >= 0 iff P >= 0, and the prior is
        # invariant to per-gene scaling, so the model is unchanged. Keeping it
        # explicit forces P to chase exp(a G) with additive steps, which
        # destabilizes the joint fit.
        knocked_down = self.kd_weight(idx, pert).unsqueeze(1).to(out.dtype)
        j = pert.clamp(min=0)
        out = out - knocked_down * (self.a[j].unsqueeze(1) * self.G[j])
        if self.beta is not None:
            out = out + self.beta[strain]
        if self.group_offset is not None:
            out = out + self.group_offset[rows]
        return out

    def kd_weight(self, idx, pert):
        """Per-cell multiplier of the knocked-down TF's effect: 0 for controls,
        kappa of the cell's guide (or 1 without per-guide strengths) otherwise."""
        w = (pert >= 0).to(self.a.dtype)
        if self.kappa is not None:
            w = w * self.kappa[self.guide[idx].clamp(min=0)]
        return w

    def nll(self, x, log_mu, keep):
        """Summed NB negative log-likelihood over entries where keep is True."""
        logp = nb_log_prob(x, log_mu, self.log_theta.unsqueeze(0))
        return -(logp * keep).sum()

    def prior_P(self):
        """-sum_k sum_{g in S_k} log(P_kg / sum_k' P_k'g)."""
        if not self.sigma_sets.any():
            return self.P.new_zeros(())
        # Index before the log: P may be exactly 0 off the prior pairs, and
        # log(0) there would give an inf * 0 = nan gradient.
        k, g = self.sigma_sets.nonzero(as_tuple=True)
        return -(torch.log(self.P[k, g]) - torch.log(self.P.sum(dim=0)[g])).sum()

    @torch.no_grad()
    def project_(self):
        self.W.copy_(project_simplex_rows(self.W))
        self.P.clamp_(min=0.0)
        self.P.copy_(torch.where(self.sigma_sets, self.P.clamp(min=self.p_floor), self.P))
        self.a.clamp_(min=0.0).mul_(self.a_mask)
        if self.A is not None:
            self.A.clamp_(min=0.0).mul_(self.a_mask)
            if self.activity == "kd_zero":
                rows, tfs = self._kd_entries()
                self.A[rows, tfs] = 0.0
        if self.delta is not None:
            self.delta.copy_(torch.maximum(self.delta, -self.a.unsqueeze(0)))
            rows, tfs = self._kd_entries()
            self.delta[rows, tfs] = -self.a[tfs]
        norms = self.G.norm(dim=1, keepdim=True)
        self.G.copy_(torch.where(norms > 0, self.G / norms.clamp(min=1e-30), self.G))
        if self.beta is not None:
            self.beta[0].zero_()
        if self.kappa is not None:  # kappa >= 0 with mean 1 over each TF's (seen) guides
            self.kappa.clamp_(min=0.0)
            R = self.a.shape[0]
            seen = (torch.ones_like(self.kappa) if self.guide_seen is None
                    else self.guide_seen.to(self.kappa.dtype))
            zeros = torch.zeros(R, dtype=self.kappa.dtype, device=self.kappa.device)
            total = zeros.index_add(0, self.guide_tf, self.kappa * seen)
            count = zeros.index_add(0, self.guide_tf, seen)
            mean = total / count.clamp(min=1)
            # unseen guides, and every guide of a TF whose guides all reached 0, are reset to 1
            ok = (total > 0)[self.guide_tf] & (seen > 0)
            self.kappa.copy_(torch.where(ok, self.kappa / mean[self.guide_tf].clamp(min=1e-30),
                                         torch.ones_like(self.kappa)))

    @torch.no_grad()
    def control_activity(self):
        """Per-TF activity in control cells: a, or the mean of A over controls."""
        if self.activity == "scalar":
            return self.a.detach().clone()
        A = self.activities()
        control = self.perturbations.to(A.device) < 0
        return (A[control] if control.any() else A).mean(dim=0)

    @torch.no_grad()
    def export_W(self):
        """Edge weights (n_genes, n_regulators): a_j * G_jg, the drop in
        log mu when TF j is knocked down. Positive means activation.
        With cell-level activity, a_j is the mean activity in control cells."""
        return (self.control_activity().unsqueeze(1) * self.G).T.contiguous()
