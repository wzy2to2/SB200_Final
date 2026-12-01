import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _as_numpy(array):
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    return np.asarray(array)


def _validated_inputs(weight_mat, allowed_mask, gt_edge_mat):
    weight_mat = _as_numpy(weight_mat)
    allowed_mask = _as_numpy(allowed_mask)
    gt_edge_mat = np.asarray(gt_edge_mat)
    if weight_mat.ndim != 2:
        raise ValueError("weight_mat must be a 2D (n_genes, n_regulators) array")
    if allowed_mask.shape != weight_mat.shape:
        raise ValueError(
            f"allowed_mask shape {allowed_mask.shape} must match "
            f"weight_mat shape {weight_mat.shape}"
        )
    if gt_edge_mat.shape != weight_mat.shape:
        raise ValueError(
            "gt_edge_mat must have shape (n_genes, n_regulators), "
            f"matching weight_mat; got {gt_edge_mat.shape}, "
            f"expected {weight_mat.shape}"
        )
    for name, array in (("weight_mat", weight_mat), ("allowed_mask", allowed_mask)):
        if not np.issubdtype(array.dtype, np.number) and not np.issubdtype(
            array.dtype, np.bool_
        ):
            raise TypeError(f"{name} must be numeric or boolean")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")
    if not np.isin(allowed_mask, [0, 1, False, True]).all():
        raise ValueError("allowed_mask values must be boolean or 0/1")
    if np.issubdtype(gt_edge_mat.dtype, np.bool_) or not np.issubdtype(
        gt_edge_mat.dtype, np.number
    ):
        raise TypeError("gt_edge_mat must be numeric and use NaN for no edge")

    has_edge = ~np.isnan(gt_edge_mat)
    if not np.isin(gt_edge_mat[has_edge], [-1, 0, 1]).all():
        raise ValueError("gt_edge_mat values must be NaN, -1, 0, or 1")
    return weight_mat, allowed_mask.astype(bool), gt_edge_mat


def _evaluation_inputs(weight_mat, allowed_mask, gt_edge_mat):
    weight_mat, allowed, gt_edge_mat = _validated_inputs(
        weight_mat, allowed_mask, gt_edge_mat
    )
    has_edge = ~np.isnan(gt_edge_mat)
    y_true = has_edge[allowed]
    scores = np.abs(weight_mat[allowed])
    return y_true, scores


def _prediction_mask(weight_mat, allowed_mask, weight_threshold, top_k):
    if not np.isfinite(weight_threshold) or weight_threshold < 0:
        raise ValueError("weight_threshold must be finite and nonnegative")
    if top_k is None:
        selected = allowed_mask.copy()
    else:
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(
            top_k, (int, np.integer)
        ):
            raise TypeError("top_k must be a nonnegative integer or None")
        if top_k < 0:
            raise ValueError("top_k must be nonnegative")
        allowed_indices = np.flatnonzero(allowed_mask)
        scores = np.abs(weight_mat).ravel()[allowed_indices]
        ranked_indices = allowed_indices[np.argsort(-scores, kind="stable")]
        selected = np.zeros(weight_mat.size, dtype=bool)
        selected[ranked_indices[:top_k]] = True
        selected = selected.reshape(weight_mat.shape)
    return selected & (np.abs(weight_mat) > weight_threshold)


def auprc(weight_mat, allowed_mask, gt_edge_mat):
    """Return average precision and precision-recall curve data. """
    y_true, scores = _evaluation_inputs(weight_mat, allowed_mask, gt_edge_mat)
    score = average_precision_score(y_true, scores)
    precision, recall_values, thresholds = precision_recall_curve(
        y_true, scores
    )
    curve = {
        "precision": precision,
        "recall": recall_values,
        "thresholds": thresholds,
    }
    return score, curve


def auroc(weight_mat, allowed_mask, gt_edge_mat):
    """Return ROC AUC and ROC curve data using absolute weights."""
    y_true, scores = _evaluation_inputs(weight_mat, allowed_mask, gt_edge_mat)
    score = roc_auc_score(y_true, scores)
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_true, scores
    )
    curve = {
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
        "thresholds": thresholds,
    }
    return score, curve


def recall(
    weight_mat,
    allowed_mask,
    gt_edge_mat,
    weight_threshold=0.0,
    top_k=None,
):
    """Fraction of eligible annotated edges recovered above the threshold."""
    W, allowed, gt_edge_mat = _validated_inputs(
        weight_mat, allowed_mask, gt_edge_mat
    )
    predicted = _prediction_mask(W, allowed, weight_threshold, top_k)
    is_known = ~np.isnan(gt_edge_mat) & allowed
    if not is_known.any():
        return np.nan
    recovered = is_known & predicted
    return float(recovered.sum() / is_known.sum())


def precision(
    weight_mat,
    allowed_mask,
    gt_edge_mat,
    weight_threshold=0.0,
    top_k=None,
):
    """Fraction of predicted edges that are annotated in the reference."""
    W, allowed, gt_edge_mat = _validated_inputs(
        weight_mat, allowed_mask, gt_edge_mat
    )
    predicted = _prediction_mask(W, allowed, weight_threshold, top_k)
    n_predicted = int(predicted.sum())
    if n_predicted == 0:
        return np.nan
    true_positives = predicted & ~np.isnan(gt_edge_mat)
    return float(true_positives.sum() / n_predicted)


def sign_accuracy(
    weight_mat,
    allowed_mask,
    gt_edge_mat,
    weight_threshold=0.0,
    top_k=None,
):
    """Fraction of known edges with matching function direction.

    Positive edge weights indicate activation and negative weights indicate
    repression. Known edges with function 0 (mixed or unannotated) count as
    correct regardless of the predicted direction. 
    """
    W, allowed, gt_edge_mat = _validated_inputs(
        weight_mat, allowed_mask, gt_edge_mat
    )
    is_known = ~np.isnan(gt_edge_mat) & _prediction_mask(
        W, allowed, weight_threshold, top_k
    )
    if not is_known.any():
        return np.nan
    predicted_function = np.sign(W)
    known_function = gt_edge_mat[is_known]
    accurate = (known_function == 0) | (predicted_function[is_known] == known_function)
    return float(accurate.mean())


def sign_accuracy_curve(weight_mat, allowed_mask, gt_edge_mat):
    """Sign accuracy across absolute weight thresholds.

    At each threshold, evaluate known edges with |W| >= threshold.
    Zero-weight edges are excluded because they have no predicted sign.
    """
    W, allowed, gt_edge_mat = _validated_inputs(
        weight_mat, allowed_mask, gt_edge_mat
    )
    is_known = ~np.isnan(gt_edge_mat) & allowed & (W != 0)

    if not is_known.any():
        return pd.DataFrame(
            columns=["threshold", "sign_accuracy", "n_edges"]
        )

    weights = W[is_known]
    functions = gt_edge_mat[is_known]

    # Sort known edges by decreasing absolute weight.
    order = np.argsort(-np.abs(weights))
    weights = weights[order]
    functions = functions[order]

    correct = (functions == 0) | (np.sign(weights) == functions)

    # Cumulative sign accuracy.
    cumulative_correct = np.cumsum(correct)
    n_edges = np.arange(1, len(weights) + 1)

    # Evaluate each unique threshold, including all tied weights.
    thresholds = np.abs(weights)
    endpoints = np.r_[
        np.flatnonzero(np.diff(thresholds) != 0),
        len(thresholds) - 1,
    ]

    return pd.DataFrame({
        "threshold": thresholds[endpoints],
        "sign_accuracy": (
            cumulative_correct[endpoints] / n_edges[endpoints]
        ),
        "n_edges": n_edges[endpoints],
    }).sort_values("threshold")


def top_new_edges(weight_mat, allowed_mask, gt_edge_mat, gene_names, regulator_names, k=20):
    """The k largest |W| entries that are not known edges."""
    W, allowed, gt_edge_mat = _validated_inputs(
        weight_mat, allowed_mask, gt_edge_mat
    )
    if k < 0:
        raise ValueError("k must be nonnegative")
    candidates = np.flatnonzero(allowed & np.isnan(gt_edge_mat))
    candidate_scores = np.abs(W).ravel()[candidates]
    order = np.argsort(candidate_scores)[::-1][:k]
    flat = candidates[order]
    genes, regs = np.unravel_index(flat, W.shape)
    return pd.DataFrame(
        {
            "regulator": np.asarray(regulator_names)[regs],
            "target": np.asarray(gene_names)[genes],
            "weight": W[genes, regs],
        }
    )

def candidate_masks(truth, gene_names, regulator_names, heldout=None,
                    excluded_genes=("dcas9", "tetr")):
    """Candidate-pair masks (n_genes, n_regulators) for edge evaluation.

    "full": every pair except self-regulation. With `heldout` (bool, genes x
    TFs, e.g. the test edges of src/g_prior.split_signed_edges) also
    "holdout": the held-out edges against unannotated pairs only; every other
    known edge and the excluded genes (dCas9 / TetR constructs) are removed,
    so edges a G prior has seen can neither help nor hurt.
    """
    truth = np.asarray(truth)
    gene_index = {g: i for i, g in enumerate(gene_names)}
    full = np.ones(truth.shape, dtype=bool)
    for j, r in enumerate(regulator_names):
        if r in gene_index:
            full[gene_index[r], j] = False
    masks = {"full": full}
    if heldout is not None:
        heldout = _as_numpy(heldout).astype(bool)
        if heldout.shape != truth.shape:
            raise ValueError("heldout must have shape (n_genes, n_regulators)")
        mask = full & (np.isnan(truth) | heldout)
        for g in excluded_genes:
            if g in gene_index:
                mask[gene_index[g], :] = False
        masks["holdout"] = mask
    return masks


def edge_metrics(score_mat, allowed_mask, gt_edge_mat, top_k=5000, sign_mat=None):
    """AUPRC / AUROC by |score| and precision, recall, hits and sign accuracy
    of the top_k pairs, for scores that may contain NaN (unscored pairs rank
    last and count in the recall denominator).

    Signs come from sign_mat (default score_mat); dual reference edges
    (function 0) count as correct, as in sign_accuracy().
    """
    score = np.nan_to_num(_as_numpy(score_mat).astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    sign = score if sign_mat is None else _as_numpy(sign_mat)
    allowed = _as_numpy(allowed_mask).astype(bool)
    truth = np.asarray(gt_edge_mat)
    known = ~np.isnan(truth)
    if score.shape != truth.shape or allowed.shape != truth.shape or sign.shape != truth.shape:
        raise ValueError("score, mask, sign and reference matrices must have the same shape")
    y = known[allowed]
    if not y.any():
        raise ValueError("no reference edges among the allowed pairs")
    magnitude = np.abs(score)
    idx = np.flatnonzero(allowed)
    order = idx[np.argsort(-magnitude.ravel()[idx], kind="stable")[:top_k]]
    predicted = np.zeros(score.size, dtype=bool)
    predicted[order] = True
    predicted = predicted.reshape(score.shape) & (magnitude > 0)
    hits = predicted & known
    n_hits = int(hits.sum())
    correct = int(((truth == 0) | (np.sign(sign) == truth))[hits].sum())
    return {
        "AUPRC": float(average_precision_score(y, magnitude[allowed])),
        "AUROC": float(roc_auc_score(y, magnitude[allowed])),
        "random_AUPRC": float(y.mean()),
        "top_k": int(top_k),
        "predictions": int(predicted.sum()),
        "hits": n_hits,
        "precision": n_hits / int(predicted.sum()) if predicted.any() else np.nan,
        "recall": n_hits / int(y.sum()),
        "sign_accuracy": correct / n_hits if n_hits else np.nan,
        "positives": int(y.sum()),
        "candidates": int(allowed.sum()),
        "unscored_candidates": int((~np.isfinite(_as_numpy(score_mat)) & allowed).sum()),
    }

def scale_per_regulator(weight_mat, allowed_mask):
    """Divide each regulator's column by its L2 norm over the allowed genes.

    Puts every TF on the same scale before TFs are merged into one ranking
    (e.g. Wald z / ||z_j||), so TFs with very broad responses do not crowd
    the top. The order of genes within a TF is unchanged.
    """
    weight_mat, allowed_mask, _ = _validated_inputs(
        weight_mat, allowed_mask, np.zeros(np.shape(weight_mat))
    )
    weights = np.where(allowed_mask, np.nan_to_num(weight_mat), 0.0)
    norms = np.linalg.norm(weights, axis=0, keepdims=True)
    return np.divide(weights, norms, out=np.zeros_like(weights), where=norms > 0)


def per_regulator_ap(weight_mat, allowed_mask, gt_edge_mat, regulator_names=None, min_known=1):
    """Average precision within each regulator's column, ranking genes by absolute weight.

    Returns a DataFrame indexed by regulator with the AP, the number of known
    edges, and the prevalence (the AP of a random ranking), for regulators with
    at least `min_known` known edges among the allowed genes.
    """
    weight_mat, allowed_mask, gt_edge_mat = _validated_inputs(weight_mat, allowed_mask, gt_edge_mat)
    names = regulator_names if regulator_names is not None else range(weight_mat.shape[1])
    rows = []
    for j, name in enumerate(names):
        genes = allowed_mask[:, j]
        y = np.isfinite(gt_edge_mat[genes, j])
        if y.sum() < min_known:
            continue
        rows.append({
            "regulator": name,
            "ap": average_precision_score(y, np.abs(np.nan_to_num(weight_mat[genes, j]))),
            "n_known": int(y.sum()),
            "prevalence": float(y.mean()),
        })
    return pd.DataFrame(rows).set_index("regulator")
