from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class GRNData:
    """Count matrix as model inputs. TBD. """

    @property
    def n_cells(self):
        return self.counts.shape[0]

    @property
    def n_genes(self):
        return self.counts.shape[1]

    def batch(self, idx):
        """Tensors (x, lib, keep) for the cells `idx`.

        keep is False for the knocked-down gene of each clone, which is left
        out of the likelihood.
        """
        return 
    
    @classmethod
    def from_anndata(cls, adata, regulator_idx, perturbation_key, layer="reads", standardize=True):
        data = cls()
        return data
