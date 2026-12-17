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


def reading_metrics(prediction, truth, fell_back, fallback):
    """What one field owes to reading and what to falling back (DESIGN-ExplainedProprioception.md):
    the fallback rate, the error and the correlation on the answered frames only, and the error of
    the constant fallback value on those same frames and on all the frames. mean_reward: by how much
    the answers beat the fallback value, |fallback - truth| - |prediction - truth|, 0 where fell_back"""
    answered = ~fell_back
    retval = {"fallback_rate": float(fell_back.mean()),
              "mean_reward": float(np.mean(np.abs(fallback - truth) - np.abs(prediction - truth))),
              "rmse_answered": float("nan"), "correlation_answered": float("nan"),
              "rmse_fallback_on_answered": float("nan"),
              "rmse_fallback": float(np.sqrt(np.mean((fallback - truth) ** 2)))}
    if answered.any():
        retval["rmse_answered"] = float(np.sqrt(np.mean((prediction[answered] - truth[answered]) ** 2)))
        retval["correlation_answered"] = float(pd.Series(prediction[answered]).corr(pd.Series(truth[answered])))
        retval["rmse_fallback_on_answered"] = float(np.sqrt(np.mean((fallback - truth[answered]) ** 2)))
    return retval


COPY_TOLERANCE = 0.01   # physical units: the examples are written in the prompt with 2 decimals


def copy_check(values, sigmas, example_values, fields):
    """The copy check of DESIGN-VLM-Evaluation.md, from the answers in physical units
    (lists of {field: value} and {field: sigma}) and the example poses:
    - copy_rate: the fraction of answers equal to one example in every field, within
      COPY_TOLERANCE of the value as written in the prompt;
    - field_copy_rate: per field, the fraction of answers equal to that field of any example;
    - copied_examples: how often each example (1..N) was copied;
    - distinct_answers, and sigma_spread: the number of distinct sigma vectors.
    A field that was not read (None) copies nothing; the field copy rates count the answered frames."""
    examples = np.array([[round(example[field], 2) for field in fields] for example in example_values])
    answers = np.array([[value[field] for field in fields] for value in values], dtype=float)   # None: nan
    read = ~np.isnan(answers)
    equal = np.abs(answers[:, None, :] - examples[None, :, :]) <= COPY_TOLERANCE + 1e-9
    whole = equal.all(axis=2)
    copied = whole.any(axis=1)
    counts = np.bincount(whole[copied].argmax(axis=1), minlength=len(examples))
    return {"answers": len(answers),
            "copy_rate": float(copied.mean()),
            "copies": int(copied.sum()),
            "field_copy_rate": {field: float(rate) for field, rate in zip(fields, equal.any(axis=1).sum(axis=0) / np.maximum(read.sum(axis=0), 1))},
            "copied_examples": {i + 1: int(n) for i, n in enumerate(counts)},
            "distinct_answers": len(np.unique(np.where(read, answers, -1e9).round(4), axis=0)),
            "sigma_spread": len({tuple(None if sigma[field] is None else round(sigma[field], 4) for field in fields) for sigma in sigmas})}
