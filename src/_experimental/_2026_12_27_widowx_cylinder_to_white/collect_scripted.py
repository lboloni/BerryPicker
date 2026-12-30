"""Demonstrations of putting the cylinder on the white area, made by a program in Gazebo.

The program uses the true pose of the cylinder. Start the simulation first:

    python src/robot/widowx/simulation/run_gazebo.py --world src/_experimental/_2026_12_27_widowx_cylinder_to_white/cylinder_on_white_area.world
    python src/_experimental/_2026_12_27_widowx_cylinder_to_white/collect_scripted.py --episodes 10

The seed gives the start of the cylinder and the place on the area.
"""

import argparse
from datetime import datetime
import pathlib
import random
import subprocess
import sys

SRC = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / "demonstration"), str(SRC)]

from exp_run_config import Config
Config.PROJECTNAME = "BerryPicker"
from demonstration import Demonstration
from demonstration_recorder import DemonstrationRecorder
from gazebo_object_participant import place_random_object


def collect(seed, recipe="automove_gazebo_widowx_cylinder"):
    random.seed(seed)
    collection_exp = Config().get_experiment("demonstration_collector", recipe)
    machine_exp = Config().get_experiment("machine", "current")
    spec = collection_exp["demonstration"]
    exp_target = Config().get_experiment(spec["exp"], spec["run"])
    name = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    demo_dir = pathlib.Path(exp_target.data_dir(), name)
    demo_dir.mkdir()
    demonstration = Demonstration(exp_target, name)
    demonstration.metadata["seed"] = seed
    place_random_object(collection_exp["random_object"], demonstration)
    # an exception if the cylinder does not get on the area
    DemonstrationRecorder.create(collection_exp, machine_exp, demonstration, demo_dir).run()
    demonstration.save_metadata()
    demonstration.move_to_video(delete_img_files=True)
    last = demonstration.annotations[-1]
    print(f"DONE seed {seed}: {demonstration.metadata['maxsteps']} steps, attempt {last['pick_place']['attempt']}, "
          f"cylinder at {last['cylinder']['pose']['x']:.3f}, {last['cylinder']['pose']['y']:.3f}, "
          f"goal {last['pick_place']['place']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, help="used internally: collect only this episode")
    args = parser.parse_args()
    if args.seed is not None:
        collect(args.seed)
        return
    for seed in range(args.first_seed, args.first_seed + args.episodes):
        print(f"=== EPISODE seed {seed}", flush=True)
        # one process for each: Interbotix allows one robot session per process
        subprocess.run([sys.executable, __file__, "--seed", str(seed)], check=True)


if __name__ == "__main__":
    main()
