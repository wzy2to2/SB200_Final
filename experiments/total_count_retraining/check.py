"""Check normalization provenance and report metric conventions."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from bs4 import BeautifulSoup

from compare import ROOT, render, score_metrics
from evaluate import auprc, auroc, precision, recall, sign_accuracy
sys.path.insert(0, str(ROOT / 'experiments'))
from experiment_inputs import load_dispersion_inputs


def main():
    truth = np.array([[1., -1., np.nan], [0., np.nan, 1.],
                      [np.nan, -1., np.nan], [1., np.nan, np.nan]])
    values = np.array([[.8, .7, .9], [-.6, .2, .5], [.1, -.4, np.nan], [0., -.3, .2]])
    mask = np.ones_like(truth, dtype=bool)
    clean = np.nan_to_num(values, nan=0.)
    for order in ('C', 'F'):
        for k in (3, 8):
            result = score_metrics(np.array(values, order=order), np.array(mask, order=order), truth, k)
            expected = [auprc(clean, mask, truth)[0], auroc(clean, mask, truth)[0],
                        precision(clean, mask, truth, top_k=k), recall(clean, mask, truth, top_k=k),
                        sign_accuracy(clean, mask, truth, top_k=k)]
            actual = [result[x] for x in ('AUPRC', 'AUROC', 'precision', 'recall', 'sign_accuracy')]
            np.testing.assert_allclose(actual, expected, atol=1e-12, equal_nan=True)
            assert result['correct_direction'] + result['wrong_direction'] == result['known_hits']
    cache_path = ROOT / 'experiments/total_count_retraining/runs/total_20261130/inputs/dispersion_total.pt'
    prepared = torch.load(cache_path, map_location='cpu', weights_only=False)
    data = SimpleNamespace(gene_names=prepared['gene_names'], regulator_names=prepared['regulator_names'])
    try:
        load_dispersion_inputs(cache_path, data, prepared['observation_names'], 'ratio',
                               ROOT / 'data/adata_filt.h5ad', prepared['data_sha256'])
    except ValueError as error:
        assert 'size_factor' in str(error)
    else:
        raise AssertionError('A total-count cache must reject a ratio fit')
    metric = score_metrics(values, mask, truth, 8)
    frame = pd.DataFrame([dict(family='Layout fixture', normalization='ratio', scoring='abs(z)',
                               margin=0., prior_fraction=0., scope=scope, variant='grid', **metric)
                          for scope in ('full', 'holdout')])
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'report.html'
        render(frame, frame, path)
        html = BeautifulSoup(path.read_text(), 'html.parser')
        assert len(html.select('table')) == 5
        assert f'{metric["AUPRC"]:.6f}' in html.get_text()
        assert f'{metric["AUROC"]:.6f}' in html.get_text()
    print('Metrics match src/evaluate for C/F arrays; normalization guard and HTML numeric output: OK')


if __name__ == '__main__':
    main()
