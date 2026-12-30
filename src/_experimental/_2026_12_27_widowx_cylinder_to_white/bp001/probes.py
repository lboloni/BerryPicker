"""Probes: small models which read one fact from a fixed latent, and their metrics.

Every probe is fitted on the training part. The strength of the regularization of the linear
probes and the epoch of the MLP are chosen on the validation part.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from pairs import JOINTS
from visual_proprioception.visproprio_models import VisProprio_SimpleMLPRegression

STRENGTHS = [10.0 ** k for k in range(-4, 5)]
PROBES = ["linear", "MLP"]
CONTROLS = ["none", "shuffled"]
# where the center of the cylinder can be, x and y: the start region and the white area (collect_pairs.py)
REGIONS = [((0.24, 0.36), (-0.15, -0.03)), ((0.2124, 0.3876), (0.0424, 0.2176))]


def _mlp(inputs, outputs, hidden):
    return VisProprio_SimpleMLPRegression({
        "encoding_size": inputs, "regressor_hidden_size_1": hidden[0],
        "regressor_hidden_size_2": hidden[1], "output_size": outputs})


def _fit_ridge(x, y, x_validation, y_validation):
    """Ridge regression with an intercept, in double precision."""
    x, y, x_validation, y_validation = (v.double() for v in (x, y, x_validation, y_validation))
    mean_x, mean_y = x.mean(0), y.mean(0)
    u, s, vt = torch.linalg.svd(x - mean_x, full_matrices=False)
    projected = u.T @ (y - mean_y)
    best = None
    for strength in STRENGTHS:
        weights = vt.T @ ((s / (s ** 2 + strength * len(x)))[:, None] * projected)
        predict = lambda z, w=weights: ((z.double() - mean_x) @ w + mean_y).float()
        loss = F.mse_loss(predict(x_validation).double(), y_validation).item()
        if best is None or loss < best[0]:
            best = loss, predict
    return best[1]


def _fit_logistic(x, y, x_validation, y_validation, classes, weights):
    best = None
    for strength in STRENGTHS:
        model = torch.nn.Linear(x.shape[1], classes).to(x.device)
        torch.nn.init.zeros_(model.weight), torch.nn.init.zeros_(model.bias)
        optimizer = torch.optim.LBFGS(model.parameters(), max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y, weights) + strength * model.weight.square().sum() / 2
            loss.backward()
            return loss
        optimizer.step(closure)
        with torch.no_grad():
            loss = F.cross_entropy(model(x_validation), y_validation, weights).item()
        if best is None or loss < best[0]:
            best = loss, model
    return best[1]


def _fit_mlp(x, y, x_validation, y_validation, outputs, loss_function, hidden, epochs):
    model = _mlp(x.shape[1], outputs, hidden).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best = math.inf, None
    for _ in range(epochs):
        for batch in torch.randperm(len(x), device=x.device).split(32):
            optimizer.zero_grad()
            loss_function(model(x[batch]), y[batch]).backward()
            optimizer.step()
        with torch.no_grad():
            loss = loss_function(model(x_validation), y_validation).item()
        if loss < best[0]:
            best = loss, {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best[1])
    return model


class Probes:
    """All the probes of one latent. z: [n, size]; table: the rows of the images."""

    def __init__(self, z, table, hidden, epochs, seed):
        self.table = table.reset_index(drop=True)
        self.hidden, self.epochs, self.seed = hidden, epochs, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        training = (self.table.group == "training").to_numpy()
        z = torch.tensor(np.asarray(z), dtype=torch.float32)
        mean, std = z[training].mean(0), z[training].std(0)
        self.z = ((z - mean) / torch.where(std > 1e-8, std, 1.0)).to(self.device)

    def _split(self, rows, y, control):
        """x and y of the training and the validation part; y shuffled for the control."""
        groups = self.table.group.to_numpy()[rows]
        result = []
        for group in ("training", "validation"):
            part = np.flatnonzero(groups == group)
            answers = y[part]
            if control == "shuffled":
                answers = answers[np.random.default_rng(self.seed).permutation(len(answers))]
            result += [self.z[rows[part]], torch.as_tensor(answers).to(self.device)]
        return result

    def regression(self, rows, targets, probe, control):
        """The predictions for the testing part of the rows, and their row numbers."""
        torch.manual_seed(self.seed)
        targets = targets.astype(np.float32)
        training = targets[self.table.group.to_numpy()[rows] == "training"]
        mean, std = training.mean(0), np.maximum(training.std(0), 1e-6)
        split = self._split(rows, (targets - mean) / std, control)
        if probe == "linear":
            predict = _fit_ridge(*split)
        else:
            predict = _fit_mlp(*split, targets.shape[1], F.mse_loss, self.hidden, self.epochs)
        testing = rows[self.table.group.to_numpy()[rows] == "testing"]
        with torch.no_grad():
            return predict(self.z[testing]).cpu().numpy() * std + mean, testing

    def classification(self, answers, probe, control):
        """Yes or no for every testing image, and the row numbers. Both answers have the same weight."""
        torch.manual_seed(self.seed)
        split = self._split(np.arange(len(answers)), answers.astype(np.int64), control)
        counts = torch.bincount(split[1], minlength=2).float()
        weights = counts.sum() / (2 * counts)
        if probe == "linear":
            model = _fit_logistic(*split, 2, weights)
        else:
            model = _fit_mlp(*split, 2, lambda p, y: F.cross_entropy(p, y, weights), self.hidden, self.epochs)
        testing = np.flatnonzero(self.table.group == "testing")
        with torch.no_grad():
            return model(self.z[testing]).argmax(1).cpu().numpy(), testing


def run_probes(z, table, hidden, epochs, seed):
    """For every testing image the results of all the probes, as one long table:
    row, fact, probe, control, and the columns of the fact."""
    import pandas as pd

    probes = Probes(z, table, hidden, epochs, seed)
    table = probes.table
    everything = np.arange(len(table))
    present = np.flatnonzero(table.present)
    places = table.loc[present, ["x", "y"]].to_numpy()
    joints = table[[f"joint_{name}" for name in JOINTS]].to_numpy()
    grippers = table[["gripper_x", "gripper_y", "gripper_z"]].to_numpy()
    results = []

    def add(fact, probe, control, testing, **columns):
        results.append(pd.DataFrame({"row": testing, "fact": fact, "probe": probe, "control": control, **columns}))

    training = table.group.to_numpy() == "training"
    for fact, rows, targets, names in (
            ("place", present, places, ["x", "y"]),
            ("joints", everything, joints, JOINTS),
            ("gripper", everything, grippers, ["x", "y", "z"])):
        # always the average of the training part, without the latent
        testing = rows[table.group.to_numpy()[rows] == "testing"]
        average = targets[training[rows]].mean(0)
        add(fact, "average", "none", testing, **{f"predicted_{n}": average[k] for k, n in enumerate(names)})
        for probe in PROBES:
            for control in CONTROLS:
                predicted, testing = probes.regression(rows, targets, probe, control)
                add(fact, probe, control, testing,
                    **{f"predicted_{n}": predicted[:, k] for k, n in enumerate(names)})
    answers = table.present.to_numpy().astype(int)
    for probe in PROBES:
        for control in CONTROLS:
            predicted, testing = probes.classification(answers, probe, control)
            add("presence", probe, control, testing, correct=predicted == answers[testing])
    return pd.concat(results, ignore_index=True)


def with_truth(results, table):
    """The results with the demonstration and the true place of each image."""
    truth = table.reset_index(drop=True).loc[results.row]
    return results.assign(demo=truth.demo.to_numpy(), true_x=truth.x.to_numpy(), true_y=truth.y.to_numpy())


def _balanced_mean(values, present):
    return (values[present].mean() + values[~present].mean()) / 2


def metrics(results, table):
    """metric -> value, of the results of one fact, probe and control."""
    fact = results.fact.iloc[0]
    truth = table.loc[results.row]
    if fact == "presence":
        present = truth.present.to_numpy()
        return {"accuracy": _balanced_mean(results.correct.to_numpy(float), present)}
    if fact == "place":
        difference = results[["predicted_x", "predicted_y"]].to_numpy() - truth[["x", "y"]].to_numpy()
        return {"error_mm": 1000 * np.median(np.linalg.norm(difference, axis=1))}
    if fact == "gripper":
        names = ["x", "y", "z"]
        difference = (results[[f"predicted_{n}" for n in names]].to_numpy()
                      - truth[[f"gripper_{n}" for n in names]].to_numpy())
        return {"error_mm": 1000 * np.median(np.linalg.norm(difference, axis=1))}
    difference = np.abs(results[[f"predicted_{n}" for n in JOINTS]].to_numpy()
                        - truth[[f"joint_{n}" for n in JOINTS]].to_numpy()).mean(0)
    return {**{f"error_rad_{n}": difference[k] for k, n in enumerate(JOINTS[:-1])},
            "error_mm_gripper_opening": 1000 * difference[-1]}


def metric_table(results, table):
    """One line for each fact, probe, control and metric."""
    import pandas as pd

    lines = []
    for (fact, probe, control), group in results.groupby(["fact", "probe", "control"], sort=False):
        for metric, value in metrics(group, table).items():
            lines.append({"fact": fact, "probe": probe, "control": control, "metric": metric, "value": value,
                          "images": len(group)})
    return pd.DataFrame(lines)
