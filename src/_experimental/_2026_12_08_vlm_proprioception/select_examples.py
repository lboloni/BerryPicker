"""Compare ways of choosing the 5 in-context examples of the VLM, on the AL5D L2 frames of VLM_szenes_01.
usage: python select_examples.py <exprun.yaml> <flow expruns> <flow results>"""
import sys, pathlib, itertools, yaml
import numpy as np
import torch
sys.path.insert(0, ".")
from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
Config().set_exprun_path(pathlib.Path(sys.argv[2])); Config().set_results_path(pathlib.Path(sys.argv[3]))
from visual_proprioception.transfer.transfer_data import kshot_rows, load_frames
from _experimental._2026_12_08_vlm_proprioception.vlm_context import to_physical
from robot.position_factory import position_fields
import torchvision

exp = yaml.safe_load(open(sys.argv[1]))
robot = Config().get_experiment(exp["robot_exp"], exp["robot_run"])
fields = position_fields(robot)
tr = load_frames(exp["training_data"], exp["image_size"], robot, exp["frame_step"])
te = load_frames(exp["testing_data"], exp["image_size"], robot, exp["frame_step"])
Y, Yt = tr["targets"].numpy(), te["targets"].numpy()
N, K = Y.shape
print(f"training {N}, test {Yt.shape[0]}, fields {fields}")

# image features: ImageNet ViT-B/16 CLS token, L2-normalized (the backbone of R1-vit, without the projection)
vit = torchvision.models.vit_b_16(weights="IMAGENET1K_V1").eval()
vit.heads = torch.nn.Identity()
norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
def feats(images):
    out = []
    with torch.no_grad():
        for b in range(0, len(images), 32):
            x = images[b:b + 32].float() / 255
            x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True)
            out.append(vit(norm(x)))
    f = torch.cat(out).numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)
F, Ft = feats(tr["images"]), feats(te["images"])

rng = np.random.default_rng(0)
lo, hi = np.percentile(Y, 2, axis=0), np.percentile(Y, 98, axis=0)

def max_gap(S):
    """per field, the largest gap between sorted example values and the ends of the training range, as a fraction"""
    g = []
    for k in range(K):
        v = np.sort(np.clip(Y[S, k], lo[k], hi[k]))
        pts = np.concatenate([[lo[k]], v, [hi[k]]])
        g.append(np.max(np.diff(pts)) / (hi[k] - lo[k]))
    return np.array(g)

def pose_score(S):
    """small is good: even spread of every field, and fields that do not move together across the examples"""
    c = np.corrcoef(Y[S].T)
    c = np.nan_to_num(c, nan=1.0)
    off = np.abs(c[~np.eye(K, dtype=bool)]).mean()
    return max_gap(S).mean() + 0.3 * off

def local_search(score, starts=200, iters=400):
    best, bs = None, np.inf
    for _ in range(starts):
        S = list(rng.choice(N, 5, replace=False)); s = score(S)
        for _ in range(iters):
            i, j = rng.integers(5), rng.integers(N)
            if j in S: continue
            T = S.copy(); T[i] = j; t = score(T)
            if t < s: S, s = T, t
        if s < bs: best, bs = S, s
    return best

def kmedoids(D, k=5, restarts=50):
    best, bc = None, np.inf
    for _ in range(restarts):
        M = list(rng.choice(len(D), k, replace=False))
        for _ in range(50):
            lab = np.argmin(D[:, M], axis=1)
            newM = []
            for c in range(k):
                idx = np.where(lab == c)[0]
                newM.append(idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=0))] if len(idx) else M[c])
            if newM == M: break
            M = newM
        cost = D[:, M].min(axis=1).sum()
        if cost < bc: best, bc = M, cost
    return best

Dimg = 1 - F @ F.T
selections = {f"random s{s}": [int(i) for i in kshot_rows(N, 5, s)] for s in range(20)}
selections["image k-medoids (no labels)"] = [int(i) for i in kmedoids(Dimg)]
selections["pose spread (all labels)"] = [int(i) for i in local_search(pose_score)]

def evaluate(S):
    S = list(S)
    sim = Ft @ F[S].T                                     # test x 5 cosine similarity
    copy = Y[S][np.argmax(sim, axis=1)]                   # a copier: the pose of the most similar example image
    w = np.exp(sim / 0.02); w /= w.sum(axis=1, keepdims=True)
    interp = w @ Y[S]                                     # an interpolator: similarity-weighted poses
    dpose = ((Yt[:, None, :] - Y[S][None]) ** 2).sum(-1)
    oracle = Y[S][np.argmin(dpose, axis=1)]               # the best possible copy (nearest example in pose)
    rmse = lambda P: np.sqrt(((P - Yt) ** 2).mean(axis=0))
    distinct = np.mean([len(np.unique(np.round(Y[S, k], 4))) for k in range(K)])
    return dict(copy=rmse(copy).mean(), interp=rmse(interp).mean(), oracle=rmse(oracle).mean(),
                gap=max_gap(S).mean(), distinct=distinct)

mean_rmse = np.sqrt(((Y.mean(0) - Yt) ** 2).mean(0)).mean()
print(f"\nmean of the training set: {mean_rmse:.3f}")
print(f"{'selection':32s} {'copy':>6s} {'interp':>6s} {'oracle':>6s} {'maxgap':>6s} {'distinct':>8s}  rows")
rand = []
for name, S in selections.items():
    e = evaluate(S)
    if name.startswith("random"): rand.append(e)
    if not name.startswith("random") or name == "random s0":
        print(f"{name:32s} {e['copy']:6.3f} {e['interp']:6.3f} {e['oracle']:6.3f} {e['gap']:6.3f} {e['distinct']:8.1f}  {S}")
r = {k: np.array([e[k] for e in rand]) for k in rand[0]}
print(f"{'random, 20 seeds: mean':32s} " + " ".join(f"{r[k].mean():6.3f}" for k in ["copy", "interp", "oracle", "gap"]) + f" {r['distinct'].mean():8.1f}")
print(f"{'random, 20 seeds: best':32s} " + " ".join(f"{r[k].min():6.3f}" for k in ["copy", "interp", "oracle", "gap"]))
for name in ["random s0", "image k-medoids (no labels)", "pose spread (all labels)"]:
    print(f"\n{name}:")
    for i in selections[name]:
        print("  frame", i, {f: round(v, 2) for f, v in to_physical(robot, Y[i].tolist()).items()})
