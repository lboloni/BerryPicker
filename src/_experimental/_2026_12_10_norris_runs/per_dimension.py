"""per_dimension.py (PLAN-Norris-2026-12-09, W9): analysis A1 (DESIGN-Methods.md): the ratio of
every method to the better R1, per pose dimension and by the role of the joint (mlp, vp_testing,
the mean over the seeds).

roles.yaml (next to this script) maps every dimension of every level run to base, shoulder,
elbow, wrist, gripper or other; it was written once from the field names (ROLE_WORDS) and may be
edited by hand: dimensions named by numbers (the AL5D L0/L1) are "other" until a person names them.

Writes <out>/per_dimension.csv and <out>/per_role.csv.

usage: python per_dimension.py <workspace> <out>
       python per_dimension.py --write-roles     (writes roles.yaml from the level runs)"""
import pathlib
import sys

import yaml

import bootstrap
import collect

ROLES = pathlib.Path(__file__).resolve().parent / "roles.yaml"
# the field name is split at "_"; the first word of this list that is one of its parts decides
# its role (so shoulder_pan is the base, panda_joint1 is joint1)
ROLE_WORDS = [("gripper", "gripper"), ("pan", "base"), ("waist", "base"), ("base", "base"),
              ("heading", "base"), ("wrist", "wrist"), ("forearm", "wrist"), ("elbow", "elbow"),
              ("shoulder", "shoulder"), ("joint1", "base"), ("joint2", "shoulder"), ("joint4", "elbow"),
              ("joint5", "wrist"), ("joint6", "wrist"), ("joint7", "wrist")]


def role(field):
    parts = field.lower().split("_")
    return next((r for word, r in ROLE_WORDS if word in parts), "other")


def write_roles():
    """roles.yaml: robot_run -> field -> role, for every level run of the datasets run"""
    from exp_run_config import Config
    from robot.position_factory import position_fields
    datasets = Config().get_experiment("transfer_datasets", "proprio_transfer_norris")
    roles = {}
    for config in datasets["configs"].values():
        for experiment, run in config["levels"].values():
            fields = position_fields(Config().get_experiment(experiment, run, create_data_dir=False))
            roles[run] = {str(f): role(str(f)) for f in fields}
    yaml.safe_dump(roles, open(ROLES, "w"), sort_keys=False)
    return roles


def per_dimension(table, roles):
    """per (configuration, level, method, k, dimension): the error and the ratio to the better R1"""
    test = table[(table["split"] == "test") & ((table["regressor"] == "mlp") | table["method"].isin(["mean", "median"]))]
    cell = ["configuration", "level", "robot_run", "k_all", "k", "dimension"]
    e = test.groupby(cell + ["method"])["rmse"].mean().reset_index()
    r1 = e[e["method"].isin(bootstrap.R1)].groupby(cell)["rmse"].min().rename("r1")
    out = e.join(r1, on=cell)
    out["ratio"] = out["rmse"] / out["r1"]
    out["role"] = [roles.get(run, {}).get(str(d), "other") for run, d in zip(out["robot_run"], out["dimension"])]
    return out


def per_role(dims):
    return dims.groupby(["configuration", "level", "method", "k_all", "k", "role"])["ratio"].mean().reset_index()


if __name__ == "__main__":
    if sys.argv[1] == "--write-roles":
        print(yaml.safe_dump(write_roles(), sort_keys=False))
        sys.exit()
    workspace, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    dims = per_dimension(collect.collect(workspace), yaml.safe_load(open(ROLES)))
    dims.to_csv(out / "per_dimension.csv", index=False)
    per_role(dims).to_csv(out / "per_role.csv", index=False)
    print("per_dimension.csv, per_role.csv ->", out)
