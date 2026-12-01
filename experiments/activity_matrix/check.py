"""Small checks for the experimental activity model."""
import pandas as pd
import torch
from activity_model import ActivityGRN, split_signed_edges


def main():
    network = torch.tensor([[1., -1., 1., -1., 0.], [1., 0., 0., 0., 0.]])
    prior, validation, test = split_signed_edges(network, seed=42)
    assert not (prior & validation).any() and not (prior & test).any() and not (validation & test).any()
    assert torch.equal(prior | validation | test, network != 0)
    assert prior[1, 0] and validation[0].any() and test[0].any()
    assert all(torch.equal(a, b) for a, b in zip((prior, validation, test), split_signed_edges(network, seed=42)))
    pert = torch.tensor([-1, 0, 1, 0])
    signs = torch.tensor([[1., -1., 0.], [0., 0., 0.]])
    metadata = pd.DataFrame({'target': ['control', 'a', 'b', 'a']}, index=['c0', 'c1', 'c2', 'c3'])
    for mode in ('free', 'kd_zero'):
        for k in (1, 2):
            model = ActivityGRN(4, 3, 2, 1, torch.zeros(3), torch.ones(3),
                                torch.ones(k, 3), pert=pert, signs=signs, activity_mode=mode)
            with torch.no_grad():
                model.G.copy_(torch.tensor([[-0.6, 0.8, 0.], [0., 0., 1.]]))
                model.A[0, 0] = -1
                model.A[1, 0] = 2
            assert torch.allclose(model.prior_G(), torch.tensor(1.0))
            model.project_()
            assert (model.A >= 0).all()
            assert torch.allclose(model.G.norm(dim=1), torch.ones(2))
            assert (model.A[1, 0] == 0) == (mode == 'kd_zero')
            out = model.log_mu(torch.arange(4), torch.zeros(4), pert, torch.zeros(4, dtype=torch.long))
            assert out.shape == (4, 3) and torch.isfinite(out).all()
            all_activity, obs = model.export_TF_activity(metadata, ['a', 'b'])
            means = model.export_TF_activity(metadata, ['a', 'b'], 'mean')
            assert obs.index.equals(metadata.index)
            assert torch.allclose(torch.tensor(means.loc['a'].values),
                                  torch.tensor(all_activity.loc[['c1', 'c3']].mean().values))
            assert model.export_G().shape == (2, 3)
            model.margin = 0.5
            assert torch.allclose(model.prior_G(), torch.tensor(2.9), atol=1e-6)
            with torch.no_grad():
                model.G[0, 2] = 100.0
            assert torch.allclose(model.prior_G(), torch.tensor(2.9), atol=1e-6)
    print('Edge splits, activity modes, sign prior, model dimensions and exports: OK')


if __name__ == '__main__':
    main()
