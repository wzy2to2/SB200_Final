"""Operon proxy from gene coordinates, for flagging CRISPRi polar effects.

CRISPRi blocks transcription elongation, so knocking down a gene also lowers
genes downstream of it in the same transcription unit. Without a curated
operon table, adjacent genes on the same strand separated by less than
`max_gap` bp are treated as co-transcribed.
"""

import numpy as np
import pandas as pd


def read_genes(features_path):
    """Gene rows (lowercased symbol, start, end, strand) from an NCBI
    *_feature_table.txt(.gz), sorted by start."""
    f = pd.read_csv(features_path, sep="\t")
    f = f.loc[f["# feature"] == "gene", ["symbol", "start", "end", "strand"]].dropna()
    f["symbol"] = f["symbol"].str.lower()
    return f.sort_values("start").reset_index(drop=True)


def downstream_pairs(genes, max_gap=40):
    """Set of (upstream, downstream) symbol pairs in the same operon proxy.

    Downstream follows the direction of transcription: increasing coordinate
    on '+', decreasing on '-'.
    """
    pairs = set()
    for strand, sub in genes.groupby("strand"):
        sub = sub.sort_values("start")
        starts, ends = sub["start"].to_numpy(), sub["end"].to_numpy()
        symbols = sub["symbol"].to_numpy()
        new_unit = np.r_[True, starts[1:] - ends[:-1] >= max_gap]
        unit_id = np.cumsum(new_unit)
        for u in np.unique(unit_id):
            members = list(symbols[unit_id == u])
            if strand == "-":
                members = members[::-1]
            for i, up in enumerate(members):
                for down in members[i + 1:]:
                    pairs.add((up, down))
    return pairs
