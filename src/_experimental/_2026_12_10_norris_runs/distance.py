"""distance.py (PLAN-Norris-2026-12-09, W9, phase 12): the distances of DESIGN-Distance.md.

- D-A, the image distance: the 2-Wasserstein (Frechet) distance between Gaussians fitted to the
  generic latents of the vp_training frames of two configurations, averaged over the seeds;
  the Mantel test (Spearman, 10,000 permutations of the robots) against the transfer loss.
- D-B, the profile distance from Delta_G (d_src, d_tgt, d_B).
- D-C, the direct distance from Delta_F: clip at 0, symmetrize, floor at eps (measured from C1),
  shortest-path closure; the changes of the closure and the asymmetry. Only for the targets
  with rho > 0.05.
- The maps: metric MDS (SMACOF, several starts) with its stress, the bootstrap clouds aligned by
  Procrustes, the dendrogram (average linkage), the heat maps.

The transfer methods are named <prefix>-from-<source> (transfer-vgg19, transfer-vit, vae-gan);
the own encoder of the same method is <own> (vgg19, vit, vae-gan) on the target.

usage: python distance.py <workspace> <out> [a|b|c ...]   (default: a)"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402
from scipy.linalg import sqrtm  # noqa: E402
from scipy.spatial import procrustes  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import bootstrap  # noqa: E402
import collect  # noqa: E402

EIGHT = ["al5d-real", "al5d-oct-sim", "so101-side", "koch-laptop", "aloha-high", "panda", "g1", "ur5"]
METHODS = {"transfer-vgg19": "vgg19", "transfer-vit": "vit", "vae-gan": "vae-gan"}
REAL5 = ["al5d-real", "so101-side", "koch-laptop", "panda", "aloha-high"]


# ---- D-A

def gaussian(z):
    z = np.asarray(z, float)
    return z.mean(0), np.cov(z, rowvar=False)


def frechet(a, b):
    """the 2-Wasserstein distance between two Gaussians (mean, covariance)"""
    (mu_a, sigma_a), (mu_b, sigma_b) = a, b
    root = sqrtm(sigma_a @ sigma_b).real
    d2 = ((mu_a - mu_b) ** 2).sum() + np.trace(sigma_a + sigma_b - 2 * root)
    return float(np.sqrt(max(d2, 0.0)))


def image_distance(latents):
    """latents: {configuration: [z of each seed]} -> the D-A matrix, the mean over the seeds"""
    names = list(latents)
    fits = {n: [gaussian(z) for z in latents[n]] for n in names}
    d = pd.DataFrame(0.0, names, names)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d.loc[a, b] = d.loc[b, a] = np.mean([frechet(x, y) for x, y in zip(fits[a], fits[b])])
    return d


def r1_latents(workspace, table, method, configs, split="training_data"):
    """{configuration: [z of each seed]} from the cached latents of the R1 stages at L1 (L3 for the
    UR5), and {configuration: [demo_index of each seed]} (None if a cache has none)"""
    rows = table[(table["method"] == method) & table["configuration"].isin(configs) & (table["split"] == "test")]
    rows = rows[["configuration", "level", "seed", "run"]].drop_duplicates()
    rows = rows.sort_values("level").drop_duplicates(["configuration", "seed"])
    out, demos = {}, {}
    for r in rows.itertuples():
        path = pathlib.Path(workspace, "results", collect.FAMILY, r.run, f"latents_{split}.pt")
        if path.exists():
            cache = torch.load(path, weights_only=True)
            out.setdefault(r.configuration, []).append(cache["z"].numpy())
            demos.setdefault(r.configuration, []).append(cache.get("demo_index"))
    complete = all(x is not None for values in demos.values() for x in values)
    return out, demos if complete else None


def mantel(d, loss, permutations=10000, seed=0):
    """Spearman correlation of the upper triangles of two matrices over the pairs where loss is
    known, and its permutation p value (the robots permuted together)"""
    names = list(d.index)
    a, b = d.loc[names, names].values, loss.loc[names, names].values
    upper = np.triu_indices(len(names), 1)
    known = ~np.isnan(b[upper])
    rho = spearmanr(a[upper][known], b[upper][known]).statistic
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(permutations):
        p = rng.permutation(len(names))
        count += spearmanr(a[p][:, p][upper][known], b[upper][known]).statistic >= rho
    return float(rho), (count + 1) / (permutations + 1)


# ---- the transfer quantities

def pair_errors(table, prefix, own, robots, k_all=True, k=None, dims=None):
    """e(A->B), e_F(B), e_G(B): the mean over the seeds of the normalized RMSE over the dimensions
    of B (dims: {configuration: [dimension, ...]}, None for all), mlp, vp_testing"""
    t = table[(table["split"] == "test") & (table["regressor"] == "mlp") & (table["k_all"] == k_all)]
    if not k_all:
        t = t[t["k"] == k]
    if dims is not None:
        t = t[[str(d) in map(str, dims.get(c, [])) for c, d in zip(t["configuration"], t["dimension"])]]

    def error(method, target):
        rows = t[(t["method"] == method) & (t["configuration"] == target)]
        return rows.groupby("seed")["rmse"].mean().mean() if len(rows) else np.nan

    e = pd.DataFrame(np.nan, robots, robots)
    for b in robots:
        for a in robots:
            e.loc[a, b] = error(own, b) if a == b else error(f"{prefix}-from-{a}", b)
    e_g = pd.Series({b: np.nanmin([error(r1, b) for r1 in bootstrap.R1]) for b in robots})
    return e, pd.Series(np.diag(e.values), robots), e_g


def deltas(e, e_f, e_g):
    """Delta_G(A, B) = ln e(A->B)/e_G(B), Delta_F(A, B) = ln e(A->B)/e_F(B), rho(B) = ln e_G(B)/e_F(B)"""
    return np.log(e / e_g), np.log(e / e_f), np.log(e_g / e_f)


# ---- D-B

def profile_distance(delta_g):
    """d_src, d_tgt and d_B from the matrix Delta_G (rows: sources, columns: targets)"""
    names = list(delta_g.index)
    g = delta_g.values
    out = {key: pd.DataFrame(0.0, names, names) for key in ("src", "tgt", "B")}
    for i, a in enumerate(names):
        for j, c in enumerate(names):
            if i == j:
                continue
            others = [k for k in range(len(names)) if k not in (i, j)]
            src = np.sqrt(np.nanmean((g[i, others] - g[j, others]) ** 2))
            tgt = np.sqrt(np.nanmean((g[others, i] - g[others, j]) ** 2))
            out["src"].iloc[i, j], out["tgt"].iloc[i, j] = src, tgt
            out["B"].iloc[i, j] = np.sqrt(0.5 * (src ** 2 + tgt ** 2))
    return out


# ---- D-C

def closure(w):
    """the shortest-path closure (Floyd-Warshall) of a symmetric weight matrix"""
    d = np.array(w, float)
    for k in range(len(d)):
        d = np.minimum(d, d[:, [k]] + d[[k], :])
    return d


def direct_distance(delta_f, eps):
    """L = max(0, Delta_F), s = (L + L^T) / 2, w = max(s, eps) off the diagonal, d = closure(w);
    and the asymmetry a = L - L^T"""
    names = list(delta_f.index)
    loss = np.clip(delta_f.values, 0, None)
    s = 0.5 * (loss + loss.T)
    w = np.maximum(s, eps)
    np.fill_diagonal(w, 0)
    d = closure(w)
    frame = lambda m: pd.DataFrame(m, names, names)  # noqa: E731
    return {"d": frame(d), "w": frame(w), "changed": frame(w - d), "asymmetry": frame(loss - loss.T)}


def epsilon(table, kinds=("vgg19", "vit", "ft-vgg19", "ft-vit"), configs=REAL5):
    """the resolution of D-C: the mean over the C1 configurations of max(0, ln e(half)/e(own)),
    with the kind of the lowest half error"""
    values = []
    for config in configs:
        best = []
        for kind in kinds:
            half = collect.errors(table, configuration=config, method=f"half-{kind}", regressor="mlp",
                                  k_all=True, split="test")
            own = collect.errors(table, configuration=config, method=kind, regressor="mlp", k_all=True, split="test")
            if len(half) and len(own):
                best.append((half["rmse"].mean(), own["rmse"].mean()))
        if best:
            half, own = min(best)
            values.append(max(0.0, np.log(half / own)))
    return float(np.mean(values)) if values else None


def is_metric(d, tolerance=1e-9):
    """the four properties of a metric"""
    d = np.asarray(d, float)
    n = len(d)
    off = ~np.eye(n, dtype=bool)
    triangle = all(d[i, k] <= d[i, j] + d[j, k] + tolerance for i in range(n) for j in range(n) for k in range(n))
    return bool(np.allclose(np.diag(d), 0) and (d[off] > 0).all() and np.allclose(d, d.T) and triangle)


# ---- the maps

def mds(d, seed=0, starts=8):
    """metric MDS of a distance matrix: coordinates and the stress (sklearn's normalized stress-1)"""
    from sklearn.manifold import MDS
    model = MDS(n_components=2, dissimilarity="precomputed", metric=True, n_init=starts, random_state=seed,
                normalized_stress=False)
    coordinates = model.fit_transform(np.asarray(d, float))
    fitted = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    upper = np.triu_indices(len(d), 1)
    stress = np.sqrt(((np.asarray(d)[upper] - fitted[upper]) ** 2).sum() / (np.asarray(d)[upper] ** 2).sum())
    return coordinates, float(stress)


def clouds(base, maps):
    """the maps of the resamples aligned to the base map by Procrustes, in the base's frame"""
    scale = np.linalg.norm(base - base.mean(0))
    return [procrustes(base, m)[1] * scale + base.mean(0) for m in maps]


def image_resamples(latents, resamples=200, seed=0, demo_index=None):
    """D-A matrices for resamples of the frames by demonstration (demo_index: {configuration: [index of each seed]})"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(resamples):
        drawn = {}
        for name, zs in latents.items():
            drawn[name] = []
            for s, z in enumerate(zs):
                demos = np.asarray(demo_index[name][s])
                chosen = rng.choice(np.unique(demos), len(np.unique(demos)))
                drawn[name].append(np.concatenate([z[demos == c] for c in chosen]))
        out.append(image_distance(drawn).values)
    return out


def plot_map(d, title, path, resamples=()):
    """the MDS map of d, with the maps of the resampled matrices as gray clouds; returns the stress"""
    coordinates, stress = mds(d.values)
    fig, ax = plt.subplots(figsize=(6, 6))
    for aligned in clouds(coordinates, [mds(r, starts=1)[0] for r in resamples]):
        ax.scatter(aligned[:, 0], aligned[:, 1], s=3, alpha=0.15, color="gray")
    ax.scatter(coordinates[:, 0], coordinates[:, 1])
    for name, (x, y) in zip(d.index, coordinates):
        ax.annotate(name, (x, y), fontsize=8)
    ax.set_title(f"{title} (stress {stress:.3f})")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return stress


def plot_tree_and_heat(d, title, stem):
    tree = linkage(squareform(d.values, checks=False), "average")
    fig, ax = plt.subplots(figsize=(6, 4))
    order = dendrogram(tree, labels=list(d.index), ax=ax)["ivl"]
    ax.set_title(title)
    fig.savefig(f"{stem}_dendrogram.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(d.loc[order, order].values, cmap="viridis")
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=8)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    fig.colorbar(image)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(f"{stem}_heat.png", dpi=120)
    plt.close(fig)


def run_a(workspace, table, out, configs, resamples=200):
    rows = []
    for method in bootstrap.R1:
        latents, demos = r1_latents(workspace, table, method, configs)
        if len(latents) < 3:
            continue
        d = image_distance(latents)
        cloud = image_resamples(latents, resamples, demo_index=demos) if demos else []
        d.to_csv(out / f"DA_{method}.csv")
        plot_tree_and_heat(d, f"D-A {method}", out / f"DA_{method}")
        rows.append({"distance": f"D-A {method}", "points": len(d),
                     "stress": plot_map(d, f"D-A {method}", out / f"DA_{method}_map.png", cloud)})
    return rows


def run_transfer(table, out, robots, which):
    rows = []
    eps = epsilon(table)
    for prefix, own in METHODS.items():
        e, e_f, e_g = pair_errors(table, prefix, own, robots)
        if e.isna().values.sum() > len(robots):
            continue                 # the matrix did not run
        delta_g, delta_f, rho = deltas(e, e_f, e_g)
        delta_g.to_csv(out / f"deltaG_{prefix}.csv")
        delta_f.to_csv(out / f"deltaF_{prefix}.csv")
        if "b" in which:
            profile = profile_distance(delta_g)
            for key, d in profile.items():
                d.to_csv(out / f"DB_{key}_{prefix}.csv")
            rows.append({"distance": f"D-B src {prefix}", "points": len(robots),
                         "stress": plot_map(profile["src"], f"D-B d_src {prefix}", out / f"DB_src_{prefix}_map.png")})
            plot_tree_and_heat(profile["src"], f"D-B d_src {prefix}", out / f"DB_src_{prefix}")
        if "c" in which and eps is not None:
            kept = [b for b in robots if rho[b] > 0.05]
            direct = direct_distance(delta_f.loc[kept, kept], eps)
            for key, d in direct.items():
                d.to_csv(out / f"DC_{key}_{prefix}.csv")
            rows.append({"distance": f"D-C {prefix}", "points": len(kept), "epsilon": eps,
                         "left_off": ", ".join(sorted(set(robots) - set(kept))),
                         "stress": plot_map(direct["d"], f"D-C {prefix}", out / f"DC_{prefix}_map.png")})
            plot_tree_and_heat(direct["d"], f"D-C {prefix}", out / f"DC_{prefix}")
    return rows


if __name__ == "__main__":
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    which = sys.argv[3:] or ["a"]
    out.mkdir(parents=True, exist_ok=True)
    table = collect.collect(workspace)
    configs = sorted(table["configuration"].unique())
    rows = run_a(workspace, table, out, configs) if "a" in which else []
    if {"b", "c"} & set(which):
        rows += run_transfer(table, out, EIGHT, which)
    pd.DataFrame(rows).to_csv(out / "distances.csv", index=False)
    print(pd.DataFrame(rows))
