"""
vlm_uncertainty.py

The per-field error and uncertainty measures of the VLM proprioception
(DESIGN-VLMProprioception.md, "The answer and its uncertainty"). All values
are normalized ([0, 1] over the range of the field).
"""
import math

import numpy as np
import pandas as pd

SIGMA_FLOOR = 1e-3


def gaussian_nll(error, sigma):
    sigma = np.maximum(sigma, SIGMA_FLOOR)
    return float(np.mean(0.5 * np.log(2 * math.pi * sigma ** 2) + error ** 2 / (2 * sigma ** 2)))


def field_metrics(prediction, sigma, truth):
    """The measures of one field over the test frames (numpy arrays [n])"""
    error = prediction - truth
    retval = {"rmse": float(np.sqrt(np.mean(error ** 2))),
              "correlation": float(pd.Series(prediction).corr(pd.Series(truth))),
              "mean_sigma": float(np.mean(sigma)),
              "coverage_1sigma": float(np.mean(np.abs(error) <= sigma)),
              "coverage_2sigma": float(np.mean(np.abs(error) <= 2 * sigma)),
              "error_sigma_spearman": float(pd.Series(np.abs(error)).corr(pd.Series(sigma), method="spearman")),
              "nll": gaussian_nll(error, sigma)}
    return retval


def mean_predictor_nll(train_targets, truth):
    """The NLL of the mean predictor: the training mean, sigma the training standard deviation"""
    return gaussian_nll(truth - train_targets.mean(), np.full_like(truth, train_targets.std()))


COPY_TOLERANCE = 0.01   # physical units: the examples are written in the prompt with 2 decimals


def copy_check(values, sigmas, example_values, fields):
    """The copy check of DESIGN-VLM-Evaluation.md, from the answers in physical units
    (lists of {field: value} and {field: sigma}) and the example poses:
    - copy_rate: the fraction of answers equal to one example in every field, within
      COPY_TOLERANCE of the value as written in the prompt;
    - field_copy_rate: per field, the fraction of answers equal to that field of any example;
    - copied_examples: how often each example (1..N) was copied;
    - distinct_answers, and sigma_spread: the number of distinct sigma vectors."""
    examples = np.array([[round(example[field], 2) for field in fields] for example in example_values])
    answers = np.array([[value[field] for field in fields] for value in values])
    equal = np.abs(answers[:, None, :] - examples[None, :, :]) <= COPY_TOLERANCE + 1e-9
    whole = equal.all(axis=2)
    copied = whole.any(axis=1)
    counts = np.bincount(whole[copied].argmax(axis=1), minlength=len(examples))
    return {"answers": len(answers),
            "copy_rate": float(copied.mean()),
            "copies": int(copied.sum()),
            "field_copy_rate": {field: float(rate) for field, rate in zip(fields, equal.any(axis=1).mean(axis=0))},
            "copied_examples": {i + 1: int(n) for i, n in enumerate(counts)},
            "distinct_answers": len(np.unique(answers.round(4), axis=0)),
            "sigma_spread": len({tuple(round(sigma[field], 4) for field in fields) for sigma in sigmas})}
