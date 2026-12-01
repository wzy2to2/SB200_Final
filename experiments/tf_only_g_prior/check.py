"""Check prior semantics and that zero prior reproduces the original GRN."""
import torch
from prior_model import PriorGRN
from model import GRN


def main():
    args = (4, 3, 2, 1, torch.zeros(3), torch.ones(3), torch.ones(1, 3))
    directions = torch.tensor([[1., -1., 0.], [0., 0., 0.]])
    base = GRN(*args, seed=5)
    model = PriorGRN(*args, directions=directions, margin=0.5, seed=5)
    assert set(base.state_dict()) == set(model.state_dict())
    for key in base.state_dict():
        assert torch.equal(base.state_dict()[key], model.state_dict()[key])
    cells, log_s, pert, strain = torch.arange(4), torch.zeros(4), torch.tensor([-1, 0, 1, -1]), torch.zeros(4, dtype=torch.long)
    assert torch.equal(base.log_mu(cells, log_s, pert, strain), model.log_mu(cells, log_s, pert, strain))
    counts, keep = torch.ones(4, 3), torch.ones(4, 3, dtype=torch.bool)
    for current in (base, model):
        optimizer = torch.optim.Adam(current.parameters(), lr=0.01)
        loss = current.nll(counts, current.log_mu(cells, log_s, pert, strain), keep)
        if current is model:
            loss = loss + 0.0 * current.prior_P()
        loss.backward()
        optimizer.step()
        current.project_()
    for key in base.state_dict():
        assert torch.allclose(base.state_dict()[key], model.state_dict()[key], atol=0, rtol=0)
    with torch.no_grad():
        model.G[0] = torch.tensor([-0.6, 0.8, 100.])
    assert torch.allclose(model.prior_P(), torch.tensor(2.9), atol=1e-6)
    with torch.no_grad():
        model.G[0, 2] = -100.
    assert torch.allclose(model.prior_P(), torch.tensor(2.9), atol=1e-6)
    model.margin = 0.0
    assert torch.allclose(model.prior_P(), torch.tensor(1.0), atol=1e-6)
    print('Original GRN compatibility and directed, dual, unknown prior behavior: OK')


if __name__ == '__main__':
    main()
