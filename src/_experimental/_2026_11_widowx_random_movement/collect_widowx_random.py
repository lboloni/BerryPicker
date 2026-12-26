"""Collect random movement episodes with the WidowX 250s, one demonstration per seed.

MOVES THE REAL ROBOT, unless started with --gazebo (then run_gazebo.py must be running).
Clear the space around the arm and keep a hand on the power switch. Between the episodes
the arm parks. Ctrl-C (once) parks the arm and ends the collection; so does the first error.
Run it in the ROS environment (src/robot/widowx/INSTALL-WIDOWX.md):

    python collect_widowx_random.py --episodes 10

To continue after an interruption, give the next seed: --first-seed 73024 --episodes 6
"""

import argparse
import pathlib
import subprocess
import sys

sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "demonstration"))

from widowx_motion_test import _stop_process, check_videos, collect, start_driver
from exp_run_config import Config


def check(demonstration):
    """The episode went through all its waypoints, with an image for every step."""
    poses = [annotation["widowx"]["pose"] for annotation in demonstration.annotations]
    for field in ("x", "y", "z"):
        values = [pose[field] for pose in poses]
        print(f"measured {field}: {min(values):.3f} to {max(values):.3f}")
    # the last waypoint is dropped in the tick after the last recorded one
    assert demonstration.annotations[-1]["automove"]["remaining_waypoints"] <= 1, \
        "the episode ended before its last waypoint"
    check_videos(demonstration)


def run_episode(arguments):
    """One episode in its own process: Interbotix allows one robot session per process."""
    episode = subprocess.Popen([sys.executable, __file__, *arguments])
    try:
        code = episode.wait()
    except KeyboardInterrupt:
        # Ctrl-C reaches the episode too; wait until it has parked the arm
        episode.wait()
        raise
    if code != 0:
        raise RuntimeError(f"The episode failed: {arguments}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gazebo", action="store_true", help="use the running simulation")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=73020)
    parser.add_argument("--seed", type=int, help="used internally: collect only this episode")
    args = parser.parse_args()
    simulation = ["--gazebo"] if args.gazebo else []
    if args.seed is not None:
        Config().runtime["automove_random_seed"] = args.seed
        check(collect("_experimental_automove_gazebo_widowx_random" if args.gazebo
                      else "_experimental_automove_widowx_random"))
        return
    if not args.gazebo:
        # after an exception the driver is left running: it may still be holding the arm
        driver = start_driver()
    for seed in range(args.first_seed, args.first_seed + args.episodes):
        print(f"=== EPISODE seed {seed}", flush=True)
        run_episode(["--seed", str(seed), *simulation])
    if not args.gazebo:
        _stop_process(driver)
    print(f"COLLECTED {args.episodes} EPISODES")


if __name__ == "__main__":
    main()
