"""Collect every G-prior / activity-design fit and reference model into one metric table.

Scopes (all candidate masks exclude self pairs; holdout/validation also exclude dcas9/tetr
targets and every other known edge):
  full        all 3,621 RegulonDB edges (includes edges used by a G prior: leaks for prior fits)
  holdout     680 test edges of the seed-42 split vs unannotated pairs
  validation  682 validation edges of the same split (used only for hyperparameter selection)
Each (family, normalization, scoring) picks the grid setting with the best validation AUPRC.
Fits that used every known signed edge as prior ("all_prior") are excluded.

Scores: |z| (scalar Wald), |aG| (scalar: a_j G_jg; cell A: a_j = mean A over control cells),
|G|, and |conditional z| where conditional Wald files exist.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/total_count_retraining'))
from regulondb import edge_matrix  # noqa: E402
from compare import score_metrics  # noqa: E402

EXP = ROOT / 'experiments'
TOTAL = EXP / 'total_count_retraining/runs/total_20261130'
OUT = Path(__file__).resolve().parent


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def arr(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def main():
    ref = load(ROOT / 'results/grn_tf_only_total.pt')
    genes, regs = list(ref['gene_names']), list(ref['regulator_names'])
    truth = edge_matrix(pd.read_csv(ROOT / 'data/tf_network.csv'), genes, regs)
    known = np.isfinite(truth)
    gi = {g: i for i, g in enumerate(genes)}
    full = np.ones(truth.shape, dtype=bool)
    for j, r in enumerate(regs):
        if r in gi:
            full[gi[r], j] = False
    split = load(TOTAL / 'scalar_tf_only_g_prior/split_m0.000_f0e+00.pt')
    test, val = arr(split['test_edges']).T, arr(split['validation_edges']).T
    def heldout_mask(edges):
        m = full & (~known | edges)
        for g in ('dcas9', 'tetr'):
            if g in gi:
                m[gi[g], :] = False
        return m
    masks = {'full': full, 'holdout': heldout_mask(test), 'validation': heldout_mask(val)}
    assert int((known & full).sum()) == 3621 and int((known & masks['holdout']).sum()) == 680
    assert int((known & masks['validation']).sum()) == 682
    rows = []

    def add(scores, **meta):
        for scoring, values in scores.items():
            values = np.asarray(values, dtype=float)
            assert values.shape == truth.shape, (meta, scoring, values.shape)
            for scope, mask in masks.items():
                for k in ((1000, 5000) if scope != 'validation' else (5000,)):
                    rows.append({**meta, 'scoring': scoring, 'scope': scope, 'top_k': k,
                                 **score_metrics(values, mask, truth, k)})

    def check(c, path):
        if list(c['gene_names']) != genes or list(c['regulator_names']) != regs:
            raise ValueError(f'gene/TF order differs: {path}')
        for key in ('test_edges', 'validation_edges'):
            if key in c and not np.array_equal(arr(c[key]).T, test if key == 'test_edges' else val):
                raise ValueError(f'{key} differ from the reference split: {path}')

    def add_scalar(path, family, norm, **meta):
        c = load(path); check(c, path)
        w = load(path.with_name(path.stem + '_wald.pt'))
        cfg = c.get('config', {})
        add({'|z|': arr(w['z']), '|aG|': arr(c['state_dict']['W'])}, family=family, normalization=norm,
            margin=c.get('margin', cfg.get('margin', 0.0)), prior_fraction=c.get('prior_fraction', cfg.get('prior_fraction', 0.0)),
            checkpoint=str(path.relative_to(ROOT)), steps=c['history'][-1]['step'], **meta)

    def add_cell(path, family, norm, wald=None, **meta):
        c = load(path); check(c, path)
        cfg = c['config']
        G, A = arr(c['G']), arr(c['A'])
        control = c['obs']['target'].astype(str).to_numpy() == 'nontargeting'
        a = A[control].mean(0)
        scores = {'|G|': G.T, '|aG|': (a[:, None] * G).T}
        if wald is not None and Path(wald).exists():
            w = load(wald)
            if list(w['gene_names']) != genes:
                raise ValueError(wald)
            scores['|conditional z|'] = arr(w['z']).T
        add(scores, family=family, normalization=norm, margin=cfg.get('margin', 0.0),
            prior_fraction=cfg.get('prior_fraction', 0.0), activity_penalty=cfg.get('activity_penalty'),
            checkpoint=str(path.relative_to(ROOT)), steps=c['history'][-1]['step'], **meta)

    sources = {
        'ratio': (EXP / 'tf_only_g_prior/runs/scalar_prior_20261129', EXP / 'activity_matrix/runs/edge_holdout_20261129',
                  EXP / 'activity_matrix/runs/margin_sweep_20261129'),
        'total': (TOTAL / 'scalar_tf_only_g_prior', TOTAL / 'activity_initial', TOTAL / 'activity_margin_tf_only'),
    }
    for norm, (scalar, initial, margin) in sources.items():
        for p in sorted(scalar.glob('split_m*.pt')):
            if not p.stem.endswith('_wald'):
                add_scalar(p, 'Scalar a + G prior', norm)
        for mode in ('kd_zero', 'free'):
            fam = f'Cell A ({mode}) + G prior'
            for p in sorted(margin.glob(f'split_{mode}_m*.pt')):
                add_cell(p, fam, norm)
            add_cell(initial / f'final_split_tf_only_{mode}.pt', fam, norm, initial / f'wald_tf_only_{mode}.pt',
                     note='initial-series final fit')
            fam = f'Sigma(perturbation W) + cell A ({mode}) + G prior'
            for p in sorted(initial.glob(f'sweep_sigma_{mode}_*.pt')):
                add_cell(p, fam, norm, note='2,000-step screening')
            add_cell(initial / f'final_split_sigma_{mode}.pt', fam, norm, initial / f'wald_sigma_{mode}.pt',
                     note='initial-series final fit')
    for p in sorted((EXP / 'activity_baseline/runs/sweep_local_20261130').glob('task_*/model.pt')):
        add_cell(p, 'Cell A = a + δ, Gaussian penalty ≤0.1 + G prior', 'total')
    for p in sorted((EXP / 'activity_baseline/runs/strong_penalty_20261130').glob('ap_*/model.pt')):
        add_cell(p, 'Cell A = a + δ, strong penalty 0.3–100, no G prior', 'total', p.with_name('wald.pt'))

    # Reference models.
    for label, fn, norm in [('TF-only (ratio)', 'grn_tf_only.pt', 'ratio'),
                            ('TF-only (total)', 'grn_tf_only_total.pt', 'total'),
                            ('TF-only + global program rank 3 (total)', 'grn_tf_on_global_total_rank3.pt', 'total')]:
        c = load(ROOT / 'results' / fn)
        w = load(ROOT / 'results' / fn.replace('.pt', '_wald.pt'))
        z = arr(w['z']) if 'z' in w else None
        scores = {'|aG|': arr(c['state_dict']['W'])}
        if z is not None:
            scores['|z|'] = z if z.shape == truth.shape else z.T
        add(scores, family=label, normalization=norm, reference=True, checkpoint=f'results/{fn}')
    sig = load(ROOT / 'results/grn_sigma.pt')
    add({'|aG|': arr(sig['state_dict']['W'])}, family='Sigma + TF (ratio)', normalization='ratio',
        reference=True, checkpoint='results/grn_sigma.pt')
    lasso = load(ROOT / 'results/grn_lasso.pt')
    lw = arr(lasso['state_dict']['W'] if 'state_dict' in lasso else lasso['W'])
    add({'|coef|': lw if lw.shape == truth.shape else lw.T}, family='LASSO', normalization='external',
        reference=True, checkpoint='results/grn_lasso.pt')
    deseq = np.zeros(truth.shape)
    ri = {r: j for j, r in enumerate(regs)}
    for tf, tg, lfc in pd.read_csv(ROOT / 'results/deseq2.csv')[['TF', 'target', 'log2FC']].itertuples(index=False, name=None):
        if tf in ri and tg in gi:
            deseq[gi[tg], ri[tf]] = -float(lfc)
    add({'|log2FC|': deseq}, family='DESeq2', normalization='external', reference=True,
        checkpoint='results/deseq2.csv')

    df = pd.DataFrame(rows)
    df['reference'] = df['reference'].fillna(False).astype(bool)
    df.to_csv(OUT / 'all_metrics.csv', index=False)
    # Validation selection per (family, normalization, scoring).
    v = df[(df.scope == 'validation') & ~df.reference]
    best = v.loc[v.groupby(['family', 'normalization', 'scoring'])['AUPRC'].idxmax(),
                 ['family', 'normalization', 'scoring', 'checkpoint', 'AUPRC']].rename(columns={'AUPRC': 'val_AUPRC'})
    sel = df[df.scope != 'validation'].merge(best, on=['family', 'normalization', 'scoring', 'checkpoint'])
    sel.to_csv(OUT / 'selected_metrics.csv', index=False)
    refs = df[df.reference & (df.scope != 'validation')]
    refs.to_csv(OUT / 'reference_metrics.csv', index=False)
    print(f'{len(df)} rows; {len(best)} selected settings')


if __name__ == '__main__':
    main()
