"""Sanity checks for data, model and dispersion code. Run from the repo root:
    python tests/check_model.py
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from scipy.stats import nbinom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import GRNData  # noqa: E402
from dispersion import estimate_dispersion  # noqa: E402
from model import GRN, nb_log_prob, project_simplex_rows  # noqa: E402
from train import _Stage, fit, initial_loadings, sigma_sets_from_csv  # noqa: E402
from shrinkage import adaptive_shrinkage  # noqa: E402
from uncertainty import bh_by_column, wald_conditional, wald_tf_only, wald_tf_only_bruteforce  # noqa: E402
from g_prior import network_pairs, prior_edges, signed_network, split_signed_edges  # noqa: E402


def check_nb():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 50, size=200).astype(float)
    mu = rng.uniform(0.1, 40, size=200)
    alpha = rng.uniform(0.01, 5, size=200)
    theta = 1 / alpha
    ref = nbinom.logpmf(x, theta, theta / (theta + mu))
    ours = nb_log_prob(torch.tensor(x), torch.tensor(np.log(mu)), torch.tensor(np.log(theta))).numpy()
    assert np.allclose(ours, ref, atol=1e-8), np.abs(ours - ref).max()
    print("ok  NB log-pmf matches scipy")


def check_simplex():
    torch.manual_seed(0)
    v = torch.randn(500, 7, dtype=torch.float64) * 2
    w = project_simplex_rows(v)
    assert (w >= 0).all() and torch.allclose(w.sum(1), torch.ones(500, dtype=torch.float64))
    # projection is the closest simplex point: beat random simplex points
    other = torch.distributions.Dirichlet(torch.ones(7, dtype=torch.float64)).sample((500,))
    assert ((v - w).norm(dim=1) <= (v - other).norm(dim=1) + 1e-12).all()
    # already-feasible rows are unchanged
    assert torch.allclose(project_simplex_rows(other), other)
    print("ok  simplex projection")


def subset_data():
    adata = ad.read_h5ad(ROOT / "data" / "adata_filt.h5ad")
    regulators = (ROOT / "data" / "tf_list.txt").read_text().split()
    rng = np.random.default_rng(0)
    ctrl = np.flatnonzero(adata.obs["target"] == "nontargeting")
    pert = np.flatnonzero(adata.obs["target"] != "nontargeting")
    cells = np.sort(np.r_[rng.choice(ctrl, 100, replace=False), rng.choice(pert, 100, replace=False)])
    sub = adata[cells]
    tf_genes = sorted(set(sub.obs["target"].astype(str)) - {"nontargeting"})
    genes = list(dict.fromkeys(list(sub.var_names[:300]) + tf_genes + ["dcas9", "tetr"]))
    sub = sub[:, genes].copy()
    return GRNData.from_anndata(sub, regulators), sub


def check_data(data, sub):
    keep = data.keep_mask(torch.arange(data.n_cells))
    excluded = [data.gene_names.index(g) for g in ("dcas9", "tetr")]
    assert not keep[:, excluded].any()
    targets = sub.obs["target"].astype(str).to_numpy()
    for i, t in enumerate(targets):
        masked = set(np.flatnonzero(~keep[i].numpy())) - set(excluded)
        expected = set() if t == "nontargeting" else {data.gene_names.index(t)}
        assert masked == expected, (i, t, masked)
    ctrl = data.is_control.numpy()
    assert abs(data.log_s[ctrl].mean()) < 1e-5
    print(f"ok  keep mask (own TF gene + dcas9/tetr) and size factors, "
          f"{data.n_cells} cells x {data.n_genes} genes")


def check_model(data):
    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control)
    assert np.all(np.isfinite(disp["alpha"])) and np.all(disp["alpha"] > 0)
    sets, names = sigma_sets_from_csv(ROOT / "data" / "sigma_factor_program.csv", data.gene_names)
    P_scale, P_tilde = initial_loadings(data, sets, len(names))
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    model = GRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
                torch.as_tensor(np.log(disp["alpha"])), P_scale, P_tilde, sigma_sets=sets,
                a_mask=has_cells)
    cells = torch.arange(data.n_cells)
    stages = [_Stage("s1", 150, {"W": .01, "P": .01, "a": .02, "G": .001, "beta": .01}, frozen={"a", "G"}),
              _Stage("s2", 300, {"W": .01, "P": .003, "a": .02, "G": .001, "beta": .01})]
    hist = fit(model, data, cells, stages, lam_sigma=1.0, log_every=50)
    losses = [h["loss"] for h in hist]
    assert losses[-1] < losses[0], losses
    end_s1 = [h["loss"] for h in hist if h["stage"] == "s1"][-1]
    assert losses[-1] <= end_s1 + 1e-4, f"joint stage made the fit worse: {end_s1} -> {losses[-1]}"
    with torch.no_grad():
        assert (model.W >= 0).all() and torch.allclose(model.W.sum(1), torch.ones(data.n_cells), atol=1e-5)
        assert (model.P >= 0).all() and (model.P[sets] >= model.p_floor).all()
        assert (model.a >= 0).all()
        assert torch.allclose(model.G.norm(dim=1), torch.ones(data.n_regulators), atol=1e-5)
        assert (model.beta[0] == 0).all()
        W = model.export_W()
        assert W.shape == (data.n_genes, data.n_regulators)
        no_cells = ~has_cells
        assert (model.a[no_cells] == 0).all()
    print(f"ok  fit: loss {losses[0]:.4f} -> {losses[-1]:.4f}; constraints hold; export {tuple(W.shape)}; "
          f"P zero fraction {float((model.P == 0).float().mean()):.3f}; "
          f"{int(no_cells.sum())} TFs without cells have a = {float(model.a[no_cells].abs().max()):.1f}")


def check_kappa_wald(data):
    """Per-guide knockdown strengths: kappa has mean 1 per TF after projection,
    and the Wald closed form still matches brute force with kappa in the TF column."""
    from train import guide_index
    pert = data.pert.numpy()
    labels = np.array([f"{p}_{i % 3}" for i, p in enumerate(pert)])
    guide, guide_tf, _ = guide_index(labels, pert)
    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control)
    P_scale, P_tilde = initial_loadings(data, None, 1)
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    model = GRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
                torch.as_tensor(np.log(disp["alpha"])), P_scale, P_tilde, a_mask=has_cells,
                guide=guide, guide_tf=guide_tf)
    cells = torch.arange(data.n_cells)
    fit(model, data, cells, [_Stage("joint", 200, {"P": .01, "a": .02, "G": .001, "beta": .01, "kappa": .05})],
        lam_sigma=0.0, log_every=100)
    k = model.kappa.detach()
    mean = torch.zeros(data.n_regulators).index_add_(0, guide_tf, k) / torch.bincount(
        guide_tf, minlength=data.n_regulators).clamp(min=1)
    assert (k >= 0).all() and torch.allclose(mean[guide_tf], torch.ones_like(k), atol=1e-5)
    assert k.std() > 0, "kappa did not move"
    # a TF whose guides all reach 0 is reset to 1
    j0 = int(guide_tf[0])
    with torch.no_grad():
        model.kappa[guide_tf == j0] = 0.0
        model.project_()
    assert torch.allclose(model.kappa[guide_tf == j0], torch.ones(int((guide_tf == j0).sum())))
    # guides without training cells stay at 1 and are left out of the mean
    per_tf = torch.bincount(guide_tf, minlength=data.n_regulators)
    u0 = int(torch.nonzero(per_tf[guide_tf] >= 2)[0])          # a guide whose TF has other guides
    seen = torch.ones(len(guide_tf), dtype=torch.bool)
    seen[u0] = False
    m2 = GRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
             torch.as_tensor(np.log(disp["alpha"])), P_scale, P_tilde, a_mask=has_cells,
             guide=guide, guide_tf=guide_tf, guide_seen=seen)
    with torch.no_grad():
        m2.kappa.copy_(torch.rand(len(guide_tf)) * 2)
        m2.project_()
    others = (guide_tf == guide_tf[u0]) & seen
    assert m2.kappa[u0] == 1 and torch.allclose(m2.kappa[others].mean(), torch.tensor(1.0))
    _, se = wald_tf_only(model, data, cells)
    genes = np.arange(0, data.n_genes, 25)
    brute = wald_tf_only_bruteforce(model, data, cells, genes)
    fin = np.isfinite(brute)
    assert (fin == np.isfinite(se[genes])).all()
    assert np.allclose(se[genes][fin], brute[fin], rtol=1e-8)
    print(f"ok  per-guide kappa: mean 1 per TF (sd {float(k.std()):.3f}); Wald closed form matches brute force")


def check_shrinkage():
    """Adaptive shrinkage recovers the null share and lowers the error on simulated sparse effects;
    a column of pure noise is shrunk to ~0."""
    rng = np.random.default_rng(0)
    n = 4000
    truth = np.where(rng.random((n, 2)) < 0.1, rng.normal(0, 1, (n, 2)), 0.0)
    truth[:, 1] = 0.0
    se = np.exp(rng.uniform(np.log(0.05), np.log(2.0), (n, 2)))
    est = truth + se * rng.normal(size=(n, 2))
    se[:5, 0] = np.inf                                       # untested entries
    eb = adaptive_shrinkage(est, se)
    pi0 = eb["pi"][:, 0]
    assert abs(pi0[0] - 0.9) < 0.03 and pi0[1] > 0.99, pi0
    fin = np.isfinite(se[:, 0])
    mse_raw = np.mean((est[fin, 0] - truth[fin, 0]) ** 2)
    mse_eb = np.mean((eb["post_mean"][fin, 0] - truth[fin, 0]) ** 2)
    assert mse_eb < 0.2 * mse_raw, (mse_raw, mse_eb)
    assert np.all(eb["post_mean"][:5, 0] == 0) and np.all(eb["lfdr"][:5, 0] == 1)
    assert np.abs(eb["post_mean"][:, 1]).max() < 0.05
    print(f"ok  adaptive shrinkage: null share {pi0[0]:.3f} (true 0.9), noise column {pi0[1]:.4f}; "
          f"MSE {mse_raw:.3f} -> {mse_eb:.3f}")


def check_wald(data, depth_slope=False):
    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control)
    P_scale, P_tilde = initial_loadings(data, None, 1)
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    model = GRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
                torch.as_tensor(np.log(disp["alpha"])), P_scale, P_tilde, a_mask=has_cells,
                depth_slope=depth_slope)
    cells = torch.arange(data.n_cells)
    fit(model, data, cells, [_Stage("joint", 200, {"W": .01, "P": .01, "a": .02, "G": .001, "beta": .01,
                                                   "gamma": .01})],
        lam_sigma=0.0, log_every=100)
    _, se = wald_tf_only(model, data, cells)
    genes = np.arange(0, data.n_genes, 25)
    brute = wald_tf_only_bruteforce(model, data, cells, genes)
    fin = np.isfinite(brute)
    assert (fin == np.isfinite(se[genes])).all()
    assert np.allclose(se[genes][fin], brute[fin], rtol=1e-8)
    # no information where a TF has no cells, or on its own (masked) gene
    assert np.isinf(se[:, ~has_cells.numpy()]).all()
    for j in np.flatnonzero(has_cells.numpy()):
        g = int(data.tf_gene_idx[j])
        if g >= 0:
            assert np.isinf(se[g, j])
    # cluster-robust SE: closed form vs brute-force sandwich, with 3 pseudo-guides per perturbation group
    cluster = (data.pert + 1).numpy() * 3 + np.arange(data.n_cells) % 3
    _, se_model, se_c, n_cl = wald_tf_only(model, data, cells, cluster=cluster)
    assert np.allclose(se_model, se, equal_nan=True)
    brute_c = wald_tf_only_bruteforce(model, data, cells, genes, cluster=cluster)
    keep_tf = n_cl > 1
    mine = se_c[genes][:, keep_tf] / np.sqrt(n_cl[keep_tf] / (n_cl[keep_tf] - 1))
    fin = np.isfinite(brute_c[:, keep_tf])
    assert (fin == np.isfinite(mine)).all()
    assert np.allclose(mine[fin], brute_c[:, keep_tf][fin], rtol=1e-8)
    p = np.array([[0.01, np.nan], [0.04, 0.5], [0.03, 0.2]])
    assert np.allclose(bh_by_column(p), [[0.03, np.nan], [0.04, 0.5], [0.04, 0.4]], equal_nan=True)
    print(f"ok  Wald SE (model-based and cluster-robust) closed form matches brute force on {len(genes)} genes"
          f"{' (with depth slope)' if depth_slope else ''}; BH")


def _tf_only(data, disp, **kwargs):
    P_scale, P_tilde = initial_loadings(data, None, 1)
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    return GRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
               torch.as_tensor(np.log(disp["alpha"])), P_scale, P_tilde, a_mask=has_cells, **kwargs)


def _load_scalar(m, scalar):
    """Copy a scalar fit into a cell-level model. The scalar model folds
    sum_j a_j G_jg into P (control cells carry no explicit TF term), so P is
    divided by exp(a G) to give the same mu (up to the eps inside
    log(W P + eps), so only genes with P well above eps are compared)."""
    m.load_state_dict(scalar.state_dict(), strict=False)
    with torch.no_grad():
        m.P.mul_(torch.exp(-(scalar.a @ scalar.G)).unsqueeze(0))


def _scalar_pattern(model, data):
    """A_ij = a_j, 0 for each knockdown cell's own TF: the scalar model as a matrix."""
    A = model.a.detach().unsqueeze(0).repeat(data.n_cells, 1)
    kd = torch.nonzero(data.pert >= 0).flatten()
    A[kd, data.pert[kd]] = 0
    return A


def check_activity_modes(data):
    """Every activity mode reduces to the scalar model at the scalar pattern;
    projections enforce the constraints; fits with a G prior run and lower it."""
    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control)
    scalar = _tf_only(data, disp)
    cells = torch.arange(data.n_cells)
    fit(scalar, data, cells, [_Stage("joint", 150, {"P": .01, "a": .02, "G": .001, "beta": .01})],
        lam_sigma=0.0, log_every=50)
    x, log_s, keep, pert, strain = data.batch(cells)
    with torch.no_grad():
        scalar.a.mul_(0.1)  # keeps P exp(-a G) far above eps
    genes = scalar.loadings()[0] > 1e-4
    for mode in ("free", "kd_zero", "baseline"):
        m = _tf_only(data, disp, activity=mode, pert=data.pert)
        _load_scalar(m, scalar)
        pattern = _scalar_pattern(scalar, data)
        with torch.no_grad():
            ref = scalar.log_mu(cells, log_s, pert, strain)
            if m.A is not None:
                m.A.copy_(pattern)
            else:
                m.delta.zero_()
            m.project_()
            out = m.log_mu(cells, log_s, pert, strain)
        diff = (out - ref)[:, genes].abs().max()
        assert diff < 1e-4, (mode, float(diff))
        assert torch.allclose(m.export_W(), scalar.export_W(), atol=1e-6), mode
        with torch.no_grad():  # constraints after projection from random values
            if m.A is not None:
                m.A.copy_(torch.randn_like(m.A))
            else:
                m.delta.copy_(torch.randn_like(m.delta))
            m.project_()
            A = m.activities()
            kd = torch.nonzero(data.pert >= 0).flatten()
            assert (A >= 0).all()
            if mode != "free":
                assert (A[kd, data.pert[kd]] == 0).all(), mode
        if mode == "baseline":
            assert m.prior_activity() > 0
    # fits with the G prior: constraints hold and the prior decreases
    edges = prior_edges(ROOT / "data" / "tf_network.csv", data.gene_names, data.regulator_names, "all")
    lr = {"P": .01, "a": .02, "A": .02, "delta": .02, "G": .001, "beta": .01}
    for mode in ("scalar", "free", "kd_zero", "baseline"):
        m = _tf_only(data, disp, activity=mode, pert=None if mode == "scalar" else data.pert,
                     directions=edges["directions"], margin=0.02)
        g0 = float(m.prior_G())
        hist = fit(m, data, cells, [_Stage("joint", 150, lr)], lam_sigma=0.0, log_every=50,
                   lam_g=0.01 * hist_nll(m, data, cells) / g0, lam_activity=1.0 if mode == "baseline" else 0.0)
        assert hist[-1]["loss"] < hist[0]["loss"], mode
        assert float(m.prior_G()) < g0, mode
        assert torch.allclose(m.G.norm(dim=1), torch.ones(data.n_regulators), atol=1e-5)
    # negative penalty: penalized pairs, held-out negatives and known edges are disjoint and cover G;
    # the split is reproducible and independent of the G-prior mode; fitting lowers the penalty
    split = prior_edges(ROOT / "data" / "tf_network.csv", data.gene_names, data.regulator_names, "split")
    known = network_pairs(ROOT / "data" / "tf_network.csv", data.gene_names, data.regulator_names)
    parts = [known, split["off"], split["neg_validation"], split["neg_test"]]
    assert (sum(p.int() for p in parts) == 1).all()
    n_unknown = (~known).sum(1).float()
    assert torch.allclose(split["neg_test"].sum(1).float(), (n_unknown * 0.1).round(), atol=0)
    none = prior_edges(ROOT / "data" / "tf_network.csv", data.gene_names, data.regulator_names, "none")
    assert torch.equal(none["off"], split["off"]) and torch.equal(none["neg_test"], split["neg_test"])
    for norm in ("l1", "l2"):
        m = _tf_only(data, disp, directions=split["directions"], margin=0.02, off_mask=split["off"], off_norm=norm)
        off0 = float(m.penalty_off_G())
        fit(m, data, cells, [_Stage("joint", 150, lr)], lam_sigma=0.0, log_every=50,
            lam_off=0.05 * hist_nll(m, data, cells) / off0)
        assert float(m.penalty_off_G()) < off0, norm
        assert torch.allclose(m.G.norm(dim=1), torch.ones(data.n_regulators), atol=1e-5)
    # l1 on W = a G: equals sum |a_j G_jg| over the mask, and a strong penalty shrinks a towards 0
    m = _tf_only(data, disp, off_mask=torch.ones(data.n_regulators, data.n_genes, dtype=torch.bool), off_target="W")
    with torch.no_grad():
        assert torch.isclose(m.penalty_off_G(), (m.a * m.a_mask).unsqueeze(1).mul(m.G).abs().sum())
    a0 = float(m.a.sum())
    fit(m, data, cells, [_Stage("joint", 150, lr)], lam_sigma=0.0, log_every=50, lam_off=1e4)
    assert float(m.a.sum()) < 0.5 * a0
    try:
        _tf_only(data, disp, activity="free", pert=data.pert, off_target="W")
        raise AssertionError("off_target W must need scalar activity")
    except ValueError:
        pass
    print("ok  activity modes (free, kd_zero, baseline) equal the scalar model at the scalar pattern; "
          "projections; fits with the G prior and the off-prior penalty")


def hist_nll(model, data, cells):
    x, log_s, keep, pert, strain = data.batch(cells)
    with torch.no_grad():
        return float(model.nll(x, model.log_mu(cells, log_s, pert, strain), keep))


def check_conditional_wald(data):
    """At the scalar pattern, the conditional Wald z of G equals the scalar Wald z of a G."""
    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control)
    scalar = _tf_only(data, disp)
    cells = torch.arange(data.n_cells)
    fit(scalar, data, cells, [_Stage("joint", 200, {"P": .01, "a": .02, "G": .001, "beta": .01})],
        lam_sigma=0.0, log_every=100)
    with torch.no_grad():
        scalar.a.mul_(0.1)
    m = _tf_only(data, disp, activity="kd_zero", pert=data.pert)
    _load_scalar(m, scalar)
    effect, se = wald_tf_only(scalar, data, cells)
    z_scalar = effect / se
    with torch.no_grad():
        m.A.copy_(_scalar_pattern(scalar, data))
    torch.backends.cuda.matmul.allow_tf32 = False
    _, z_cond, _ = wald_conditional(m, data, cells)
    genes = (scalar.loadings()[0] > 1e-4).numpy()
    both = np.isfinite(se) & np.isfinite(z_cond) & genes[:, None]
    ref = (np.isfinite(se) & genes[:, None]).sum()
    # the conditional form inverts each gene's whole information matrix, so a gene with a
    # near-singular TF column (one or two cells per TF in this subset) is dropped entirely
    assert both.sum() > 0.5 * ref, (int(both.sum()), int(ref))
    assert np.allclose(z_cond[both], z_scalar[both], rtol=1e-3, atol=1e-4), \
        np.abs(z_cond[both] - z_scalar[both]).max()
    print(f"ok  conditional Wald z equals the scalar Wald z at the scalar pattern ({int(both.sum())} pairs)")


def check_edge_split(data):
    signs = signed_network(ROOT / "data" / "tf_network.csv", data.gene_names, data.regulator_names)
    prior, validation, test = split_signed_edges(signs, 42)
    assert torch.equal(prior | validation | test, signs != 0)
    assert not (prior & validation).any() and not (prior & test).any() and not (validation & test).any()
    assert ((prior.sum(1) > 0) == ((signs != 0).sum(1) > 0)).all(), "every TF with edges keeps a prior edge"
    again = split_signed_edges(signs, 42)
    assert all(torch.equal(a, b) for a, b in zip((prior, validation, test), again))
    print(f"ok  edge split: {int(prior.sum())} prior / {int(validation.sum())} validation / "
          f"{int(test.sum())} test, disjoint and reproducible")


if __name__ == "__main__":
    check_nb()
    check_simplex()
    check_shrinkage()
    data, sub = subset_data()
    check_data(data, sub)
    check_model(data)
    check_wald(data)
    check_wald(data, depth_slope=True)
    check_kappa_wald(data)
    check_edge_split(data)
    check_activity_modes(data)
    check_conditional_wald(data)
