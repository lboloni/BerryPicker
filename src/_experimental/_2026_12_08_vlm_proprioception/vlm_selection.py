"""
vlm_selection.py

The choice of the N labelled examples in the context of the VLM
(paper-RAS2027-ProprioTransfer/design/historic/DESIGN-VLM-ExampleSelection.md):
- random: kshot_rows(n, N, seed), the examples of the P0 runs;
- kmedoids (the default): k-medoids on the ImageNet ViT-B/16 features of the
  training images, on a random 80% of the training frames drawn with the seed;
  it reads no label;
- pose_spread: a reference that reads every training label: spreads each field
  over its range and keeps the fields from moving together.

And the stand-in scores of a set of examples (copy, interp, oracle), which show
what the examples allow before any VLM runs.
"""
import numpy as np
import torch
import torchvision

from visual_proprioception.transfer.transfer_data import kshot_rows

SUBSAMPLE = 0.8
KMEDOIDS_STARTS = 50
POSE_SPREAD_STARTS, POSE_SPREAD_SWAPS = 200, 400
INTERP_TEMPERATURE = 0.02


def image_features(images, cache=None):
    """The L2-normalized CLS features of ImageNet ViT-B/16 (the backbone of R1-vit, without
    its projection) of uint8 images [N, 3, H, W], as numpy [N, 768]. Computed on the CPU,
    so that a stage does not take GPU memory from its llama-servers; cached in `cache`."""
    if cache is not None and cache.exists():
        return np.load(cache)
    vit = torchvision.models.vit_b_16(weights="IMAGENET1K_V1").eval()
    vit.heads = torch.nn.Identity()
    normalize = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    out = []
    with torch.no_grad():
        for start in range(0, len(images), 64):
            x = images[start:start + 64].float() / 255
            x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True)
            out.append(vit(normalize(x)))
    features = torch.cat(out).numpy()
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    if cache is not None:
        np.save(cache, features)
    return features


def kmedoids(distance, k, rng, fixed=()):
    """k-medoids by alternation, KMEDOIDS_STARTS random starts; the medoids in `fixed`
    (indexes of distance) stay. Returns the medoids of the start with the smallest cost."""
    fixed = list(fixed)
    free = [i for i in range(len(distance)) if i not in fixed]
    best, best_cost = None, np.inf
    for _ in range(KMEDOIDS_STARTS):
        medoids = fixed + list(rng.choice(free, k - len(fixed), replace=False))
        for _ in range(50):
            label = np.argmin(distance[:, medoids], axis=1)
            moved = list(fixed)
            for c in range(len(fixed), k):
                members = np.where(label == c)[0]
                moved.append(int(members[np.argmin(distance[np.ix_(members, members)].sum(axis=0))])
                             if len(members) else medoids[c])
            if moved == medoids:
                break
            medoids = moved
        cost = distance[:, medoids].min(axis=1).sum()
        if cost < best_cost:
            best, best_cost = medoids, cost
    return best


def max_gaps(targets, selection, low, high):
    """Per field, the largest gap between the sorted example values and the ends of the
    training range [low, high], as a fraction of that range"""
    gaps = []
    for k in range(targets.shape[1]):
        values = np.sort(np.clip(targets[selection, k], low[k], high[k]))
        points = np.concatenate([[low[k]], values, [high[k]]])
        gaps.append(np.max(np.diff(points)) / (high[k] - low[k]))
    return np.array(gaps)


def pose_spread(targets, n, rng):
    """Local search for the set with the smallest mean largest gap plus 0.3 times the mean
    absolute correlation between the fields across the examples"""
    low, high = np.percentile(targets, 2, axis=0), np.percentile(targets, 98, axis=0)
    off_diagonal = ~np.eye(targets.shape[1], dtype=bool)

    def score(selection):
        correlation = np.nan_to_num(np.corrcoef(targets[selection].T), nan=1.0)
        return max_gaps(targets, selection, low, high).mean() + 0.3 * np.abs(correlation[off_diagonal]).mean()

    best, best_score = None, np.inf
    for _ in range(POSE_SPREAD_STARTS):
        selection = list(rng.choice(len(targets), n, replace=False))
        value = score(selection)
        for _ in range(POSE_SPREAD_SWAPS):
            i, j = rng.integers(n), int(rng.integers(len(targets)))
            if j in selection:
                continue
            trial = selection.copy()
            trial[i] = j
            trial_value = score(trial)
            if trial_value < value:
                selection, value = trial, trial_value
        if value < best_score:
            best, best_score = selection, value
    return best


def select_examples(method, n, seed, features=None, targets=None, fixed=None):
    """The rows of the training set shown as examples (a LongTensor of n rows).
    random and kmedoids read no label; kmedoids needs the image features of the training
    frames, pose_spread their normalized targets [N, k]. fixed: rows that must be in a
    kmedoids set (the nested sets of the transfer study)."""
    if method == "random":
        return kshot_rows(len(features) if features is not None else len(targets), n, seed)
    rng = np.random.default_rng(seed)
    if method == "kmedoids":
        fixed = list(fixed or [])
        others = [i for i in range(len(features)) if i not in fixed]
        subset = fixed + sorted(rng.choice(others, round(SUBSAMPLE * len(features)) - len(fixed),
                                           replace=False).tolist())
        f = features[subset]
        medoids = kmedoids(1 - f @ f.T, n, rng, fixed=range(len(fixed)))
        return torch.tensor([subset[m] for m in medoids])
    return torch.tensor(pose_spread(np.asarray(targets), n, rng))   # pose_spread


def stand_in_scores(selection, features, targets, test_features, test_targets):
    """The mean normalized RMSE over the fields of three estimators that need no VLM:
    copy (the pose of the example with the most similar image), interp (the similarity-
    weighted average of the example poses) and oracle (the example nearest in pose)"""
    selection = list(selection)
    examples = targets[selection]
    similarity = test_features @ features[selection].T
    copy = examples[np.argmax(similarity, axis=1)]
    weights = np.exp((similarity - similarity.max(axis=1, keepdims=True)) / INTERP_TEMPERATURE)
    interp = (weights / weights.sum(axis=1, keepdims=True)) @ examples
    oracle = examples[np.argmin(((test_targets[:, None, :] - examples[None]) ** 2).sum(-1), axis=1)]

    def rmse(prediction):
        return float(np.sqrt(((prediction - test_targets) ** 2).mean(axis=0)).mean())

    low, high = np.percentile(targets, 2, axis=0), np.percentile(targets, 98, axis=0)
    return {"copy": rmse(copy), "interp": rmse(interp), "oracle": rmse(oracle),
            "max_gap": float(max_gaps(targets, selection, low, high).mean()),
            "distinct_values": float(np.mean([len(np.unique(np.round(examples[:, k], 4)))
                                              for k in range(targets.shape[1])]))}
