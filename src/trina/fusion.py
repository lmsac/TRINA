"""Combine full-view component scores using the selected model configuration."""

import numpy as np
from scipy.special import softmax


def probabilities(scores, temperature=1., active=None):
    result = np.asarray(scores, dtype=np.float32).copy()
    if not np.isfinite(result).all() or temperature <= 0:
        raise ValueError('Nonfinite scores or invalid temperature')
    result /= temperature
    if active is not None:
        if not np.any(active):
            raise ValueError('No active classes')
        result[:, ~np.asarray(active)] = -np.inf
    return softmax(result, axis=1)


def combine(config, bert, classifier, retrieval, support):
    family = config['family']
    if family == 'classifier':
        return classifier
    if family == 'retrieval':
        return retrieval
    rw = np.asarray(config['retrieval_weight'] * np.maximum(support, 1.) ** (-config['support_exponent']), dtype=np.float32)
    if family == 'kmer_retrieval':
        return (1. - rw) * classifier + rw * retrieval
    cw = config['classifier_weight']
    return (1. - rw - cw) * bert + cw * classifier + rw * retrieval
