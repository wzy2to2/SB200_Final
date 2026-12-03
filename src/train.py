"""Fit the sigma + TF GRN model (or its TF-only / null variants).

Usage (from the repo root, in the sb200 env):
    python src/train.py --model sigma   --out results/grn_sigma.pt
    python src/train.py --model tf_only --out results/grn_tf_only.pt
    python src/train.py --model null    --out results/grn_null.pt --holdout 0.2

Cell-level TF activity and the signed G prior (see src/g_prior.py):
    python src/train.py --model tf_only --size_factor total --activity kd_zero \
        --g_prior split --margin 0 --prior_fraction 0.01 --out results/grn_kd_zero_prior.pt
    # plus an l1 penalty on unannotated pairs (held-out negatives exempt), or on all of G
    python src/train.py --model tf_only --size_factor total \
        --g_prior split --margin 0 --prior_fraction 0.01 --off_fraction 0.01 --off_scope negatives \
        --out results/grn_tf_only_total_gprior_neg.pt
    python src/train.py --model tf_only --size_factor total --off_fraction 0.01 --off_scope all \
        --out results/grn_tf_only_total_l1.pt
    # plain lasso on the edge weights W = a G (absolute weight; the only penalty that helped |W| ranking)
    python src/train.py --model tf_only --size_factor total --off_target W --off_lambda 5 --off_scope all \
        --out results/grn_tf_only_total_l1W5.pt
    python src/train.py --model tf_only --size_factor total --activity baseline \
        --activity_penalty 1 --out results/grn_baseline_ap1.pt

Shared programs, then TF effects on top of them (two steps):
    python src/train.py --model shared --w_level perturbation --extra_components 1 \
        --out results/shared_programs.pt
    python src/train.py --model tf_only --offset_from results/shared_programs.pt \
        --out results/grn_tf_on_shared.pt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data import GRNData
from dispersion import estimate_dispersion
from g_prior import G_PRIOR_MODES, prior_edges
from model import ACTIVITIES, GRN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARE_EPS = 1e-3


def sigma_sets_from_csv(path, gene_names):
    """(K, n_genes) bool membership matrix and the sorted sigma names."""
    df = pd.read_csv(path)
    names = sorted(df["regulator"].unique())
    gene_index = {g: i for i, g in enumerate(gene_names)}
    sets = torch.zeros(len(names), len(gene_names), dtype=torch.bool)
    for r, t in zip(df["regulator"], df["target"]):
        if t in gene_index:
            sets[names.index(r), gene_index[t]] = True
    return sets, names


def initial_loadings(data, sigma_sets, n_sigma, n_free=0):
    """P_scale (control mean of size-normalized counts) and P_tilde init.

    P_tilde_kg = K * share_kg so that W = 1/K reproduces the control mean.
    share is uniform over known sigmas of g (SHARE_EPS elsewhere), uniform
    over all K for genes with no known sigma. The last n_free rows of
    sigma_sets are free components (no prior); they start with share 1/K for
    every gene.
    """
    ctrl = data.is_control
    norm = data.counts[ctrl] / data.log_s[ctrl].exp().unsqueeze(1)
    mean = norm.mean(dim=0)
    positive = mean[mean > 0]
    P_scale = mean.clamp(min=float(positive.min()) / 10)
    if sigma_sets is None:
        return P_scale, torch.ones(1, data.n_genes)
    sets = sigma_sets[: n_sigma - n_free]
    known = sets.float()
    share = torch.where(sets, 1.0, SHARE_EPS)
    share = torch.where(known.sum(0, keepdim=True) > 0, share, torch.ones_like(share))
    share = share / share.sum(dim=0, keepdim=True)
    if n_free:
        share = torch.cat([share * (1 - n_free / n_sigma),
                           torch.full((n_free, share.shape[1]), 1.0 / n_sigma)])
    return P_scale, n_sigma * share


class _Stage:
    def __init__(self, name, steps, lr, frozen=()):
        self.name, self.steps, self.lr, self.frozen = name, steps, lr, set(frozen)


def guide_index(guide_labels, pert):
    """Index the knockdown cells' guides. Returns per-cell guide ids (-1 for
    controls), each guide's TF, and the guide names; asserts every guide
    targets a single TF."""
    kd = pert >= 0
    codes, names = pd.factorize(guide_labels[kd])
    guide = np.full(len(pert), -1)
    guide[kd] = codes
    guide_tf = np.full(len(names), -1)
    guide_tf[codes] = pert[kd]
    assert (guide_tf[codes] == pert[kd]).all(), "a guide targets several TFs"
    return torch.as_tensor(guide), torch.as_tensor(guide_tf), list(names)


def offset_source_config(shared):
    """Settings of the fit an --offset_from file was computed from: a shared
    checkpoint's own config, or for a src/global_program.py file the config of
    the TF-only checkpoint it factorized."""
    if "group_offset" not in shared:
        return shared["config"]
    if "source_config" in shared:
        return shared["source_config"]
    src = Path(shared["config"]["checkpoint"])  # files written before source_config was recorded
    src = src if src.is_absolute() else PROJECT_ROOT / src
    return torch.load(src, map_location="cpu", weights_only=False)["config"]


ACTIVITY_PARAMS = {"a", "A", "delta"}


def _param_groups(model):
    groups = []
    for name in ("W", "P", "a", "A", "delta", "G", "beta", "gamma", "kappa"):
        p = getattr(model, name, None)
        if p is None or (name == "W" and model.n_sigma == 1) or (name == "a" and model.A is not None):
            continue
        groups.append({"params": [p], "lr": 0.0, "name": name})
    return groups


def _reset_adam_at_zero(opt, model):
    """Zero Adam's first moment for P entries pinned at 0 by the projection,
    so stale momentum does not delay their return when the gradient flips."""
    state = opt.state.get(model.P)
    if state and "exp_avg" in state:
        pinned = model.P.detach() == 0
        state["exp_avg"].masked_fill_(pinned & (state["exp_avg"] > 0), 0.0)


def fit(model, data, cells, stages, lam_sigma, tol=1e-5, window=100, max_decays=5,
        log_every=100, lam_g=0.0, lam_activity=0.0, lam_off=0.0):
    """Projected Adam with step decay.

    Loss per entry: (NLL + lam_sigma prior_P + lam_g prior_G + lam_off penalty_off_G)
    / entries + lam_activity prior_activity. Freezing "a" in a stage freezes every
    activity parameter (a, A, delta) and switches the TF term off.

    One optimizer is shared by all stages, so Adam's moment estimates and each
    group's learning-rate reductions carry over: a group that converged with
    small steps in one stage does not restart at full step size in the next
    (that overshoots at the optimum and drives the loss up). Frozen groups get
    lr = 0; a group that becomes active for the first time starts at its stage
    lr with fresh Adam state. When the loss improves by less than `tol`
    (relative) over `window` steps, the active groups' learning rates are
    halved; a stage stops after `max_decays` halvings or stage.steps steps.
    """
    x, log_s, keep, pert, strain = data.batch(cells)
    n_entries = float(keep.sum())
    history = []
    opt = torch.optim.Adam(_param_groups(model))
    scale = {g["name"]: 1.0 for g in opt.param_groups}
    was_active = set()
    for stage in stages:
        frozen = stage.frozen | (ACTIVITY_PARAMS if "a" in stage.frozen else set())
        model.reset_activity_("a" not in stage.frozen)
        active = {g["name"] for g in opt.param_groups} - frozen
        for group in opt.param_groups:
            name = group["name"]
            if name in active and name not in was_active:
                opt.state.pop(group["params"][0], None)
            group["lr"] = stage.lr[name] * scale[name] if name in active else 0.0
        was_active |= active
        losses, decays, last_decay = [], 0, 0
        bar = tqdm(range(stage.steps), desc=stage.name, leave=False)
        for step in bar:
            opt.zero_grad()
            nll = model.nll(x, model.log_mu(cells, log_s, pert, strain), keep)
            prior = model.prior_P()
            loss = (nll + lam_sigma * prior) / n_entries
            if lam_g:
                prior_g = model.prior_G()
                loss = loss + lam_g * prior_g / n_entries
            if lam_off:
                off_g = model.penalty_off_G()
                loss = loss + lam_off * off_g / n_entries
            if lam_activity:
                prior_act = model.prior_activity(cells)
                loss = loss + lam_activity * prior_act
            loss.backward()
            opt.step()
            model.project_()
            _reset_adam_at_zero(opt, model)
            value = loss.item()
            if step % log_every == 0 or step == stage.steps - 1:
                record = {
                    "stage": stage.name, "step": step, "loss": value,
                    "nll_per_entry": nll.item() / n_entries, "prior": prior.item(),
                    "P_zero_frac": float((model.P == 0).float().mean()),
                }
                if lam_g:
                    record["prior_G"] = prior_g.item()
                if lam_off:
                    record["off_G"] = off_g.item()
                if lam_activity:
                    record["prior_activity"] = prior_act.item()
                history.append(record)
                bar.set_postfix(loss=f"{value:.5f}")
            losses.append(value)
            plateau = (step - last_decay > window
                       and min(losses[:-window]) - min(losses[-window:]) < tol * abs(value))
            if plateau:
                if decays == max_decays:
                    history.append({"stage": stage.name, "step": step, "loss": value,
                                    "nll_per_entry": nll.item() / n_entries,
                                    "prior": prior.item(), "converged": True})
                    break
                for group in opt.param_groups:
                    if group["name"] in active:
                        group["lr"] /= 2
                        scale[group["name"]] /= 2
                decays, last_decay = decays + 1, step
    return history


def heldout_nll(model, data, cells, steps=300, lr=0.01, lam_activity=0.0):
    """Per-entry NLL on held-out cells.

    Genes are split in two halves: the held-out cells' per-cell parameters
    (sigma activities W_i, and cell-level TF activities A_i or delta_i) are
    folded in on even genes with everything else frozen, and the NLL is
    reported on odd genes, so per-cell parameters never see the scored entries.
    delta is folded in under the training penalty (lam_activity times the mean
    of delta^2 over the held-out rows, against the per-entry NLL).
    With W shared per perturbation group (cell_group), held-out cells use their
    group's fitted W.
    """
    x, log_s, keep, pert, strain = data.batch(cells)
    genes = torch.arange(data.n_genes, device=x.device)
    fold_in = keep & (genes % 2 == 0).unsqueeze(0)
    score = keep & (genes % 2 == 1).unsqueeze(0)
    folded = [model.W] if model.n_sigma > 1 and model.cell_group is None else []
    folded += [p for p in (model.A, model.delta) if p is not None]
    if folded:
        n_fold = float(fold_in.sum())
        for p in model.parameters():
            p.requires_grad_(False)
        for p in folded:
            p.requires_grad_(True)
        opt = torch.optim.Adam(folded, lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = model.nll(x, model.log_mu(cells, log_s, pert, strain), fold_in)
            if lam_activity:
                loss = loss + lam_activity * n_fold * model.prior_activity(cells)
            loss.backward()
            opt.step()
            model.project_()
        for p in model.parameters():
            p.requires_grad_(True)
    with torch.no_grad():
        nll = model.nll(x, model.log_mu(cells, log_s, pert, strain), score)
    return float(nll) / float(score.sum())


def split_guides(pert, guide_labels, holdout, seed):
    """Hold out whole guides: within each perturbation group (controls included), a
    `holdout` share of its guides (at least one when the group has two or more), so
    held-out colonies never share a guide with training colonies."""
    rng = np.random.default_rng(seed)
    pert = pert.cpu().numpy()
    guide_labels = np.asarray(guide_labels)
    test = []
    for p in np.unique(pert):
        idx = np.flatnonzero(pert == p)
        guides = np.unique(guide_labels[idx])
        if len(guides) < 2:
            continue
        n = max(1, int(np.floor(holdout * len(guides))))
        held = rng.choice(guides, n, replace=False)
        test.extend(idx[np.isin(guide_labels[idx], held)])
    test = np.sort(np.array(test, dtype=int))
    train = np.setdiff1d(np.arange(len(pert)), test)
    return train, test


def split_cells(pert, holdout, seed):
    """Stratified by perturbation: hold out `holdout` of each group's cells."""
    rng = np.random.default_rng(seed)
    pert = pert.cpu().numpy()
    test = []
    for p in np.unique(pert):
        idx = np.flatnonzero(pert == p)
        n = int(round(holdout * len(idx)))
        if len(idx) - n >= 1:
            test.extend(rng.choice(idx, n, replace=False))
    test = np.sort(np.array(test, dtype=int))
    train = np.setdiff1d(np.arange(len(pert)), test)
    return train, test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["sigma", "tf_only", "null", "shared"], required=True,
                        help="shared = sigma programs (plus free components) without TF effects")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adata", type=Path, default=PROJECT_ROOT / "data" / "adata_filt.h5ad")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout", type=float, default=0.0)
    parser.add_argument("--holdout_by", choices=["cell", "guide"], default="cell",
                        help="hold out random colonies of each perturbation, or whole guides")
    parser.add_argument("--holdout_guide_key", default="spacer", help="obs column naming each colony's guide")
    parser.add_argument("--holdout_complement", action="store_true",
                        help="fit on the held-out part instead (the other half of a split-half pair)")
    parser.add_argument("--no_batch_offset", action="store_true")
    parser.add_argument("--guide_key", default=None,
                        help="obs column naming each cell's guide (e.g. spacer): learn a knockdown strength "
                             "kappa per guide, mean 1 over each TF's guides")
    parser.add_argument("--size_factor", choices=["ratio", "total"], default="ratio",
                        help="per-cell depth: median-of-ratios against controls, or total counts")
    parser.add_argument("--depth_slope", action="store_true",
                        help="per-gene slope on the log size factor (counts may scale non-proportionally with depth)")
    parser.add_argument("--w_level", choices=["cell", "perturbation"], default="cell",
                        help="one sigma mix W per cell, or one per perturbation group (controls = one group)")
    parser.add_argument("--extra_components", type=int, default=0,
                        help="free components (no sigma prior) added to the sigma programs")
    parser.add_argument("--offset_from", type=Path, default=None,
                        help="a --model shared fit, or a file with a precomputed group_offset (src/global_program.py); "
                             "it becomes a fixed per-perturbation offset and TF effects are fitted on top")
    parser.add_argument("--lam_sigma_frac", type=float, default=0.1,
                        help="lambda_sigma = frac * initial NLL / number of prior pairs")
    parser.add_argument("--activity", choices=ACTIVITIES, default="scalar",
                        help="TF activity matrix A: scalar a_j (original), free per-cell A >= 0, kd_zero "
                             "(free with the knocked-down TF at 0), or baseline A = a + delta")
    parser.add_argument("--activity_penalty", type=float, default=0.0,
                        help="--activity baseline: weight of mean(delta^2), added to the per-entry loss")
    parser.add_argument("--g_prior", choices=G_PRIOR_MODES, default="none",
                        help="signed G prior on RegulonDB edges: none, all signed edges, or the prior part "
                             "of the per-TF edge split (validation / test edges withheld)")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="G prior: penalize sign_jg * G_jg below this margin")
    parser.add_argument("--prior_fraction", type=float, default=0.01,
                        help="G prior: lambda_G = fraction * initial NLL / initial prior_G")
    parser.add_argument("--off_fraction", type=float, default=0.0,
                        help="penalty on G (see --off_scope): lambda_off = fraction * initial NLL / initial "
                             "penalty (0 = off)")
    parser.add_argument("--off_scope", choices=["negatives", "all"], default="negatives",
                        help="negatives: unannotated pairs minus the held-out negatives (src/g_prior.py); "
                             "all: every entry of G (plain sparsity)")
    parser.add_argument("--off_target", choices=["G", "W"], default="G",
                        help="penalize G (unit-norm rows: l1 collapses each row onto few genes) or the edge "
                             "weight W = a G (a plain lasso; --activity scalar only)")
    parser.add_argument("--off_lambda", type=float, default=None,
                        help="absolute penalty weight on the summed-NLL scale (loss = NLL + lambda * penalty); "
                             "overrides --off_fraction. For l1 on W, W_jg is zeroed roughly when "
                             "lambda > |W_jg| / SE_jg^2")
    parser.add_argument("--off_norm", choices=["l1", "l2"], default="l1",
                        help="penalty: sum |G| (l1, sparse) or sum G^2 (l2) over the penalized pairs")
    parser.add_argument("--neg_fraction", type=float, default=0.1,
                        help="share of each TF's unannotated pairs held out as validation and as test negatives")
    parser.add_argument("--split_seed", type=int, default=42, help="seed of the --g_prior split edge split")
    parser.add_argument("--network", type=Path, default=PROJECT_ROOT / "data" / "tf_network.csv",
                        help="signed TF network for the G prior")
    parser.add_argument("--patience", type=int, default=100,
                        help="steps without relative improvement 1e-5 before the learning rate is halved")
    parser.add_argument("--steps1", type=int, default=500)
    parser.add_argument("--steps2", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.model not in ("sigma", "shared") and (args.extra_components or args.w_level != "cell"):
        parser.error("--extra_components and --w_level apply only to --model sigma or shared")
    if args.model in ("null", "shared") and (args.activity != "scalar" or args.g_prior != "none"):
        parser.error("--activity and --g_prior need TF effects (--model tf_only or sigma)")
    if args.activity != "scalar" and args.guide_key:
        parser.error("--guide_key (per-guide kappa) applies only to --activity scalar")
    if args.activity_penalty and args.activity != "baseline":
        parser.error("--activity_penalty applies only to --activity baseline")
    if args.off_target == "W" and args.activity != "scalar":
        parser.error("--off_target W needs --activity scalar")
    if not 0 <= args.neg_fraction < 0.5:
        parser.error("--neg_fraction must be in [0, 0.5)")
    if not (args.margin >= 0 and args.prior_fraction >= 0 and args.activity_penalty >= 0
            and args.off_fraction >= 0 and (args.off_lambda is None or args.off_lambda >= 0)) or args.patience < 1:
        parser.error("margin, prior_fraction, off_fraction, off_lambda and activity_penalty must be nonnegative; "
                     "patience positive")
    # --off_lambda (absolute weight) overrides --off_fraction (weight relative to the initial NLL)
    use_off = args.off_lambda > 0 if args.off_lambda is not None else args.off_fraction > 0
    torch.manual_seed(args.seed)
    t0 = time.time()

    import anndata as ad
    adata = ad.read_h5ad(args.adata)
    regulators = (PROJECT_ROOT / "data" / "tf_list.txt").read_text().split()
    data = GRNData.from_anndata(adata, regulators, size_factor=args.size_factor).to(args.device)
    holdout_labels = adata.obs[args.holdout_guide_key].astype(str).to_numpy() if args.holdout_by == "guide" else None
    guide = guide_tf = guide_names = None
    if args.guide_key:
        guide, guide_tf, guide_names = guide_index(adata.obs[args.guide_key].astype(str).to_numpy(),
                                                   data.pert.cpu().numpy())
        print(f"guides: {len(guide_tf)} for {len(set(guide_tf.tolist()))} TFs")
    del adata
    print(f"data: {data.n_cells} cells x {data.n_genes} genes, {data.n_regulators} TFs, "
          f"strains {data.strain_names} ({time.time() - t0:.0f}s)")

    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control, args.device)
    print(f"dispersion: trend a0={disp['trend_coef'][0]:.3f} a1={disp['trend_coef'][1]:.3f}, "
          f"prior var {disp['prior_var']:.3f}, median alpha {np.median(disp['alpha']):.3f}, "
          f"outliers {int(disp['outlier'].sum())} ({time.time() - t0:.0f}s)")

    if args.model in ("sigma", "shared"):
        sigma_sets, sigma_names = sigma_sets_from_csv(
            PROJECT_ROOT / "data" / "sigma_factor_program.csv", data.gene_names)
        if args.extra_components:
            sigma_sets = torch.cat([sigma_sets, torch.zeros(args.extra_components, data.n_genes, dtype=torch.bool)])
            sigma_names = sigma_names + [f"free{k + 1}" for k in range(args.extra_components)]
    else:
        sigma_sets, sigma_names = None, ["baseline"]
    P_scale, P_tilde = initial_loadings(data, sigma_sets, len(sigma_names),
                                        args.extra_components if sigma_sets is not None else 0)
    groups = (data.pert + 1).cpu()  # 0 = controls, j + 1 = knockdown of TF j
    cell_group = groups if (args.w_level == "perturbation" or args.offset_from) else None
    group_offset = None
    if args.offset_from:
        assert args.model == "tf_only", "--offset_from is for fitting TF effects on top of shared programs"
        shared = torch.load(args.offset_from, map_location="cpu", weights_only=False)
        assert list(shared["gene_names"]) == data.gene_names
        source = offset_source_config(shared)
        for key, default in (("size_factor", "ratio"), ("depth_slope", False)):
            if source.get(key, default) != getattr(args, key):
                parser.error(f"{args.offset_from} comes from a fit with {key}={source.get(key, default)}, "
                             f"but this fit uses {key}={getattr(args, key)}")
        if "group_offset" in shared:  # precomputed, e.g. by src/global_program.py
            group_offset = shared["group_offset"].float()
        else:  # a --model shared --w_level perturbation checkpoint
            shared_params = shared["params"]
            assert "cell_group" in shared_params, "--offset_from needs a --w_level perturbation shared fit"
            log_wp = torch.log(shared_params["W"] @ (shared_params["P"] * shared_params["P_scale"]) + 1e-8)
            group_offset = log_wp - log_wp[0]  # relative to controls; the baseline is refitted
        assert group_offset.shape == (data.n_regulators + 1, data.n_genes), "offset must be (1 + n_TFs) x n_genes"
        print(f"offset from {args.offset_from}: per-group |offset| median {group_offset.abs().median():.3f}")
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    no_cells = [r for r, h in zip(data.regulator_names, has_cells.tolist()) if not h]
    if no_cells:
        print(f"TFs without knockdown cells (a fixed at 0): {no_cells}")

    if args.holdout > 0:
        if args.holdout_by == "guide":
            train, test = split_guides(data.pert, holdout_labels, args.holdout, args.seed)
        else:
            train, test = split_cells(data.pert, args.holdout, args.seed)
        if args.holdout_complement:
            train, test = test, train
    else:
        train, test = np.arange(data.n_cells), np.array([], dtype=int)
    edges = prior_edges(args.network, data.gene_names, data.regulator_names, args.g_prior, args.split_seed,
                        args.neg_fraction)
    if args.g_prior != "none":
        print(f"G prior ({args.g_prior}): {int(edges['prior'].sum())} prior edges, "
              f"{int(edges['validation'].sum())} validation, {int(edges['test'].sum())} test; margin {args.margin}")
    off_mask = None
    if use_off:
        off_mask = edges["off"] if args.off_scope == "negatives" else torch.ones_like(edges["off"])
        print(f"{args.off_norm} penalty on {args.off_target} over {args.off_scope}: {int(off_mask.sum())} "
              f"penalized pairs; held-out negatives {int(edges['neg_validation'].sum())} validation, "
              f"{int(edges['neg_test'].sum())} test")
    guide_seen = None
    if guide is not None:  # guides with no training cells keep kappa = 1 and stay out of the mean
        g_train = guide[torch.as_tensor(train)]
        guide_seen = torch.bincount(g_train[g_train >= 0], minlength=len(guide_tf)) > 0

    model = GRN(
        data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
        log_alpha=torch.as_tensor(np.log(disp["alpha"])),
        P_scale=P_scale.cpu(), P_tilde_init=P_tilde,
        sigma_sets=sigma_sets, batch_offset=not args.no_batch_offset,
        a_mask=has_cells.cpu(), seed=args.seed,
        cell_group=cell_group, group_offset=group_offset, depth_slope=args.depth_slope,
        guide=guide, guide_tf=guide_tf, guide_seen=guide_seen,
        activity=args.activity, pert=None if args.activity == "scalar" else data.pert.cpu(),
        directions=edges["directions"], margin=args.margin,
        off_mask=off_mask, off_norm=args.off_norm, off_target=args.off_target,
    ).to(args.device)
    train_t = torch.as_tensor(train, device=args.device)

    lam_sigma = 0.0
    if sigma_sets is not None:
        with torch.no_grad():
            x, log_s, keep, pert, strain = data.batch(train_t)
            nll0 = float(model.nll(x, model.log_mu(train_t, log_s, pert, strain), keep))
        lam_sigma = args.lam_sigma_frac * nll0 / int(sigma_sets.sum())
        print(f"lambda_sigma = {lam_sigma:.1f} (initial NLL {nll0:.3e}, {int(sigma_sets.sum())} prior pairs)")
    lam_g = 0.0
    if edges["directions"] is not None and args.prior_fraction > 0:
        with torch.no_grad():
            x, log_s, keep, pert, strain = data.batch(train_t)
            nll0 = float(model.nll(x, model.log_mu(train_t, log_s, pert, strain), keep))
            prior_g0 = float(model.prior_G())
        lam_g = args.prior_fraction * nll0 / prior_g0 if prior_g0 > 0 else 0.0
        print(f"lambda_G = {lam_g:.4g} (initial NLL {nll0:.3e}, initial prior_G {prior_g0:.4g})")
    lam_off = 0.0
    if use_off and args.off_lambda is not None:
        lam_off = args.off_lambda
        print(f"lambda_off = {lam_off:.4g} (absolute)")
    elif use_off:
        with torch.no_grad():
            x, log_s, keep, pert, strain = data.batch(train_t)
            nll0 = float(model.nll(x, model.log_mu(train_t, log_s, pert, strain), keep))
            off0 = float(model.penalty_off_G())
        lam_off = args.off_fraction * nll0 / off0 if off0 > 0 else 0.0
        print(f"lambda_off = {lam_off:.4g} (initial NLL {nll0:.3e}, initial off penalty {off0:.4g})")

    lr = {"W": 0.01, "P": 0.01, "a": 0.02, "A": 0.02, "delta": 0.02, "G": 0.001, "beta": 0.01,
          "gamma": 0.01, "kappa": 0.01}
    lr2 = dict(lr, P=0.003)
    if args.model == "sigma":
        stages = [_Stage("sigma_only", args.steps1, lr, frozen={"a", "G"}),
                  _Stage("joint", args.steps2, lr2)]
    elif args.model == "tf_only":
        stages = [_Stage("joint", args.steps2, lr)]
    elif args.model == "shared":
        stages = [_Stage("shared_programs", args.steps1, lr, frozen={"a", "G"})]
    else:
        stages = [_Stage("baseline_only", args.steps2, lr, frozen={"a", "G"})]
    history = fit(model, data, train_t, stages, lam_sigma, window=args.patience,
                  lam_g=lam_g, lam_activity=args.activity_penalty, lam_off=lam_off)
    print(f"fit done: loss {history[-1]['loss']:.6f}, NLL/entry {history[-1]['nll_per_entry']:.5f} "
          f"({time.time() - t0:.0f}s)")

    W_export = model.export_W().cpu()
    result = {}
    if len(test):
        result["heldout_nll_per_entry"] = heldout_nll(model, data, torch.as_tensor(test, device=args.device),
                                                      lam_activity=args.activity_penalty)
        print(f"held-out NLL/entry (odd genes): {result['heldout_nll_per_entry']:.5f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {"W": W_export},
        "gene_names": data.gene_names,
        "regulator_names": data.regulator_names,
        "params": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "sigma_names": sigma_names,
        "strain_names": data.strain_names,
        "guide_names": guide_names,
        "dispersion": disp,
        "lam_sigma": lam_sigma,
        "lam_G": lam_g,
        "lam_off": lam_off,
        # G-prior edge sets (genes x TFs like state_dict['W']); recomputable with src/g_prior.py
        **({} if args.g_prior == "none" else {
            f"{k}_edges": edges[k].T.contiguous() for k in ("prior", "validation", "test")}),
        # held-out negatives (genes x TFs), stored for every fit so any run can be checked against them
        **{f"{k}_edges": edges[k].T.contiguous() for k in ("neg_validation", "neg_test")},
        "A": None if args.activity == "scalar" else model.activities().detach().cpu(),
        "history": history,
        "result": result,
        "train_cells": train,
        "test_cells": test,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }, args.out)
    print(json.dumps({"out": str(args.out), **result}))


if __name__ == "__main__":
    main()
