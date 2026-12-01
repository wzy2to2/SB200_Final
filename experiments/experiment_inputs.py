"""Validate prepared dispersion inputs shared by experimental GRN fits."""
import hashlib

import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_dispersion_inputs(path, data, observation_names, size_factor, data_path, data_hash=None):
    prepared = torch.load(path, map_location='cpu', weights_only=False)
    expected = {
        'size_factor': size_factor, 'gene_names': data.gene_names,
        'regulator_names': data.regulator_names, 'observation_names': list(observation_names),
        'data_sha256': data_hash or file_sha256(data_path),
    }
    for key, value in expected.items():
        if prepared.get(key) != value:
            raise ValueError(f'Dispersion input mismatch for {key}: {path}')
    return prepared['dispersion']
