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
