"""Fit the sigma + TF GRN model (or its TF-only / null variants).

Usage (from the repo root, in the sb200 env):
    python src/train.py --model sigma   --out results/grn_sigma.pt
    python src/train.py --model tf_only --out results/grn_tf_only.pt
    python src/train.py --model null    --out results/grn_null.pt --holdout 0.2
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
from model import GRN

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


def initial_loadings(data, sigma_sets, n_sigma):
    """P_scale (control mean of size-normalized counts) and P_tilde init.

    P_tilde_kg = K * share_kg so that W = 1/K reproduces the control mean.
    share is uniform over known sigmas of g (SHARE_EPS elsewhere), uniform
    over all K for genes with no known sigma.
    """
    ctrl = data.is_control
    norm = data.counts[ctrl] / data.log_s[ctrl].exp().unsqueeze(1)
    mean = norm.mean(dim=0)
    positive = mean[mean > 0]
    P_scale = mean.clamp(min=float(positive.min()) / 10)
    if sigma_sets is None:
        return P_scale, torch.ones(1, data.n_genes)
    known = sigma_sets.float()
    share = torch.where(sigma_sets, 1.0, SHARE_EPS)
    share = torch.where(known.sum(0, keepdim=True) > 0, share, torch.ones_like(share))
    share = share / share.sum(dim=0, keepdim=True)
    return P_scale, n_sigma * share


class _Stage:
    def __init__(self, name, steps, lr, frozen=()):
        self.name, self.steps, self.lr, self.frozen = name, steps, lr, set(frozen)


def _param_groups(model):
    groups = []
    for name in ("W", "P", "a", "G", "beta"):
        p = getattr(model, name)
        if p is None or (name == "W" and model.n_sigma == 1):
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
        log_every=100):
    """Projected Adam with step decay.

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
        if "a" in stage.frozen:
            with torch.no_grad():
                model.a.zero_()
        elif model.a.detach().max().item() == 0:
            with torch.no_grad():
                model.a.fill_(0.1).mul_(model.a_mask)
        active = {g["name"] for g in opt.param_groups} - stage.frozen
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
            loss.backward()
            opt.step()
            model.project_()
            _reset_adam_at_zero(opt, model)
            value = loss.item()
            if step % log_every == 0 or step == stage.steps - 1:
                history.append({
                    "stage": stage.name, "step": step, "loss": value,
                    "nll_per_entry": nll.item() / n_entries, "prior": prior.item(),
                    "P_zero_frac": float((model.P == 0).float().mean()),
                })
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


def heldout_nll(model, data, cells, steps=300, lr=0.01):
    """Per-entry NLL on held-out cells.

    Genes are split in two halves: the held-out cells' sigma activities W_i
    are folded in on even genes with everything else frozen, and the NLL is
    reported on odd genes, so per-cell W never sees the scored entries.
    """
    x, log_s, keep, pert, strain = data.batch(cells)
    genes = torch.arange(data.n_genes, device=x.device)
    fold_in = keep & (genes % 2 == 0).unsqueeze(0)
    score = keep & (genes % 2 == 1).unsqueeze(0)
    if model.n_sigma > 1:
        for p in model.parameters():
            p.requires_grad_(False)
        model.W.requires_grad_(True)
        opt = torch.optim.Adam([model.W], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            model.nll(x, model.log_mu(cells, log_s, pert, strain), fold_in).backward()
            opt.step()
            model.project_()
        for p in model.parameters():
            p.requires_grad_(True)
    with torch.no_grad():
        nll = model.nll(x, model.log_mu(cells, log_s, pert, strain), score)
    return float(nll) / float(score.sum())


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
    parser.add_argument("--model", choices=["sigma", "tf_only", "null"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adata", type=Path, default=PROJECT_ROOT / "data" / "adata_filt.h5ad")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout", type=float, default=0.0)
    parser.add_argument("--no_batch_offset", action="store_true")
    parser.add_argument("--lam_sigma_frac", type=float, default=0.1,
                        help="lambda_sigma = frac * initial NLL / number of prior pairs")
    parser.add_argument("--steps1", type=int, default=500)
    parser.add_argument("--steps2", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    t0 = time.time()

    import anndata as ad
    adata = ad.read_h5ad(args.adata)
    regulators = (PROJECT_ROOT / "data" / "tf_list.txt").read_text().split()
    data = GRNData.from_anndata(adata, regulators).to(args.device)
    del adata
    print(f"data: {data.n_cells} cells x {data.n_genes} genes, {data.n_regulators} TFs, "
          f"strains {data.strain_names} ({time.time() - t0:.0f}s)")

    disp = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control, args.device)
    print(f"dispersion: trend a0={disp['trend_coef'][0]:.3f} a1={disp['trend_coef'][1]:.3f}, "
          f"prior var {disp['prior_var']:.3f}, median alpha {np.median(disp['alpha']):.3f}, "
          f"outliers {int(disp['outlier'].sum())} ({time.time() - t0:.0f}s)")

    if args.model == "sigma":
        sigma_sets, sigma_names = sigma_sets_from_csv(
            PROJECT_ROOT / "data" / "sigma_factor_program.csv", data.gene_names)
    else:
        sigma_sets, sigma_names = None, ["baseline"]
    P_scale, P_tilde = initial_loadings(data, sigma_sets, len(sigma_names))
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    no_cells = [r for r, h in zip(data.regulator_names, has_cells.tolist()) if not h]
    if no_cells:
        print(f"TFs without knockdown cells (a fixed at 0): {no_cells}")

    model = GRN(
        data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
        log_alpha=torch.as_tensor(np.log(disp["alpha"])),
        P_scale=P_scale.cpu(), P_tilde_init=P_tilde,
        sigma_sets=sigma_sets, batch_offset=not args.no_batch_offset,
        a_mask=has_cells.cpu(), seed=args.seed,
    ).to(args.device)

    if args.holdout > 0:
        train, test = split_cells(data.pert, args.holdout, args.seed)
    else:
        train, test = np.arange(data.n_cells), np.array([], dtype=int)
    train_t = torch.as_tensor(train, device=args.device)

    lam_sigma = 0.0
    if sigma_sets is not None:
        with torch.no_grad():
            x, log_s, keep, pert, strain = data.batch(train_t)
            nll0 = float(model.nll(x, model.log_mu(train_t, log_s, pert, strain), keep))
        lam_sigma = args.lam_sigma_frac * nll0 / int(sigma_sets.sum())
        print(f"lambda_sigma = {lam_sigma:.1f} (initial NLL {nll0:.3e}, {int(sigma_sets.sum())} prior pairs)")

    lr = {"W": 0.01, "P": 0.01, "a": 0.02, "G": 0.001, "beta": 0.01}
    lr2 = dict(lr, P=0.003)
    if args.model == "sigma":
        stages = [_Stage("sigma_only", args.steps1, lr, frozen={"a", "G"}),
                  _Stage("joint", args.steps2, lr2)]
    elif args.model == "tf_only":
        stages = [_Stage("joint", args.steps2, lr)]
    else:
        stages = [_Stage("baseline_only", args.steps2, lr, frozen={"a", "G"})]
    history = fit(model, data, train_t, stages, lam_sigma)
    print(f"fit done: loss {history[-1]['loss']:.6f}, NLL/entry {history[-1]['nll_per_entry']:.5f} "
          f"({time.time() - t0:.0f}s)")

    result = {}
    if len(test):
        result["heldout_nll_per_entry"] = heldout_nll(model, data, torch.as_tensor(test, device=args.device))
        print(f"held-out NLL/entry (odd genes): {result['heldout_nll_per_entry']:.5f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {"W": model.export_W().cpu()},
        "gene_names": data.gene_names,
        "regulator_names": data.regulator_names,
        "params": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "sigma_names": sigma_names,
        "strain_names": data.strain_names,
        "dispersion": disp,
        "lam_sigma": lam_sigma,
        "history": history,
        "result": result,
        "train_cells": train,
        "test_cells": test,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }, args.out)
    print(json.dumps({"out": str(args.out), **result}))


if __name__ == "__main__":
    main()
