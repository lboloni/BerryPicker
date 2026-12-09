"""
transfer_regressor.py

The regressor stage of the transfer flows (Train_TransferRegressor.ipynb):
the cached latents of a split, the regressors (mlp, ridge, ridge_meta, knn)
and the predictions of every (K, regressor).
"""
import math
import pathlib

import pandas as pd
import torch
import torch.nn.functional as F

from visual_proprioception.visproprio_models import VisProprio_SimpleMLPRegression
from visual_proprioception.transfer.transfer_data import kshot_rows, physical_errors
from visual_proprioception.transfer.transfer_models import RidgeRegressor, ridge_fit

# the keys a latent cache must have; an older cache without them is recomputed
CACHE_KEYS = {"z", "y", "demo_index", "frame_index"}


def cached_latents(caches, load):
    """The latents of a split. caches is a list of (path, image_size, encode):
    the latents of each are cached in path; encode(frames) computes them from
    the frames that load(image_size) returns (load_frames). The frames are
    loaded only if a cache is missing or old, once per image size. Returns z
    (the latents of all caches, concatenated along the features), y,
    demo_index and frame_index."""
    frames = {}
    values = []
    for path, image_size, encode in caches:
        path = pathlib.Path(path)
        value = torch.load(path, weights_only=True) if path.exists() else None
        if value is None or not CACHE_KEYS <= set(value):
            size = tuple(image_size)
            if size not in frames:
                frames[size] = load(image_size)
            value = {"z": encode(frames[size]), "y": frames[size]["targets"],
                     "demo_index": frames[size]["demo_index"], "frame_index": frames[size]["frame_index"]}
            torch.save(value, path)
        values.append(value)
    retval = dict(values[0])
    retval["z"] = torch.cat([value["z"] for value in values], dim=1)
    return retval


def knn_predict(z_train, y_train, z_test, neighbors):
    """The mean of the labels of the neighbors nearest training latents"""
    rows = torch.cdist(z_test, z_train).topk(neighbors, dim=1, largest=False).indices
    return y_train[rows].mean(1)


def fit_predict(regressor, z_train, y_train, z_test, exp, seed, device, sp=None):
    """Fits the regressor on the training latents and predicts the test targets.
    ridge_meta uses the lambda of the SP sp."""
    if regressor == "ridge_meta":
        return RidgeRegressor(ridge_fit(z_train, y_train, sp.log_lambda()))(z_test)
    mean = z_train.mean(0)
    std = z_train.std(0, unbiased=False).clamp_min(1e-6)
    z_train, z_test = (z_train - mean) / std, (z_test - mean) / std
    if regressor == "ridge":
        return RidgeRegressor(ridge_fit(z_train, y_train, math.log(exp["ridge_lambda"])))(z_test)
    if regressor == "knn":
        return knn_predict(z_train, y_train, z_test, min(5, z_train.shape[0]))
    if regressor != "mlp":
        raise ValueError(f"Unknown regressor {regressor}")
    torch.manual_seed(seed)
    model = VisProprio_SimpleMLPRegression({
        "encoding_size": z_train.shape[1], "output_size": y_train.shape[1],
        "regressor_hidden_size_1": exp["regressor_hidden_size"],
        "regressor_hidden_size_2": exp["regressor_hidden_size"]}).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=exp["learning_rate"])
    generator = torch.Generator().manual_seed(seed)
    z_train, y_train = z_train.to(device), y_train.to(device)
    n = z_train.shape[0]
    model.train()
    for _ in range(exp["regressor_steps"]):
        rows = torch.randint(n, (min(exp["batch_size"], n),), generator=generator).to(device)
        optimizer.zero_grad()
        loss = F.mse_loss(model(z_train[rows]), y_train[rows])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(z_test.to(device)).cpu()


def run_regressors(training, testing, exp, exp_robot, fields, seed, device, sp=None):
    """Fits the regressors of exp for every K of k_shots. Returns the results
    table (one row per K, regressor and joint) and the predictions: a dict with
    y, demo_index, frame_index of the test frames and pred, from "<k>|<regressor>"
    (k is the number of frames used, or all) to the predictions."""
    rows = []
    predictions = {"y": testing["y"], "demo_index": testing["demo_index"],
                   "frame_index": testing["frame_index"], "pred": {}}
    for k in exp["k_shots"]:
        selection = kshot_rows(training["z"].shape[0], k, seed)
        y_train = training["y"][selection]
        pred = {"mean": y_train.mean(0, keepdim=True).expand_as(testing["y"]).clone(),
                "median": y_train.median(0, keepdim=True).values.expand_as(testing["y"]).clone()}
        for regressor in exp["regressors"]:
            pred[regressor] = fit_predict(regressor, training["z"][selection], y_train, testing["z"],
                                          exp, seed, device, sp)
        for regressor, prediction in pred.items():
            predictions["pred"][f'{"all" if k is None else len(selection)}|{regressor}'] = prediction
            rmse = ((prediction - testing["y"]) ** 2).mean(0).sqrt().tolist()
            for field, value, (physical, unit) in zip(fields, rmse, physical_errors(exp_robot, rmse)):
                rows.append({"target": exp["target"], "method": exp["method"], "regressor": regressor,
                             "seed": seed, "k": len(selection), "k_all": k is None, "joint": field,
                             "rmse": value, "rmse_physical": physical, "unit": unit, "sp_run": exp["sp_run"]})
    return pd.DataFrame(rows), predictions
