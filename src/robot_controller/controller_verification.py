"""Teacher-forced verification of a trained robot controller.

See robot_controller/DESIGN-BehaviorCloningFlow.md.
"""

import numpy as np
import pandas as pd
import torch

from robot.position_factory import position_fields
from robot_controller.training_data import RobotControllerSequenceDataset


def teacher_forcing(
        controller, entry, sensor_exp, robot_exp, output_size,
        input_label="image_input", output_label="robot_output", joints_label=None,
        **dataset_kwargs):
    """Return (predicted, target) arrays of shape [T, output_size] for one
    demonstration, feeding each recorded frame to the controller. The
    frames are preprocessed as in training, and the target at step t is the
    recorded normalized action at t+1. A step without a controller output
    (the warm-up of a sliding-window LSTM) is a row of NaN. The measured
    joints, the recorded action at step t, go to joints_label, if given."""
    dataset = RobotControllerSequenceDataset(
        [entry], sensor_exp, robot_exp, sequence_length=1,
        output_size=output_size, **dataset_kwargs)
    controller.reset_context()
    predicted, target = [], []
    for index in range(len(dataset)):
        images, action = dataset[index]
        _, timestep = dataset.samples[index]
        controller.receive_input(input_label, images[-1].unsqueeze(0), timestep)
        if joints_label is not None:
            joints = dataset.sources[0][0].get_action(
                timestep, type=dataset.action_type, exp=robot_exp)
            controller.receive_input(joints_label, torch.tensor(
                np.array(joints.to_normalized_vector(robot_exp)),
                dtype=torch.float32), timestep)
        controller.propagate()
        output = controller.read_output(output_label)
        if output is None:
            predicted.append(np.full(output_size, np.nan))
        else:
            predicted.append(
                torch.as_tensor(output).detach().cpu().reshape(-1).numpy())
        target.append(action.numpy())
    return np.stack(predicted), np.stack(target)


def compare_with_staying(predicted, target, exp_robot):
    """How good the predictions of one demonstration are, as a table with a row
    for each field: the mean absolute error in the units of the robot, the same
    for "stay where you are", and their ratio (above 1: worse than not moving).
    The row "all" is the mean of the normalized errors. The column right is the
    fraction of the steps in which the gripper is on the right side of the
    middle of its range (open or closed). Steps without a prediction, and the
    first step, whose current position is not a target, do not count."""
    fields = position_fields(exp_robot)
    valid = ~np.isnan(predicted[1:]).any(axis=1)
    error = np.abs(predicted[1:] - target[1:])[valid].mean(axis=0)
    # the recorded action is the measured position: the target of a step is
    # where the arm is at the next step
    stay = np.abs(target[:-1] - target[1:])[valid].mean(axis=0)
    units = np.array([exp_robot["POS_MAX"][field] - exp_robot["POS_MIN"][field]
                      for field in fields])
    table = pd.DataFrame(
        {"error": error * units, "stay": stay * units}, index=fields)
    table.loc["all"] = [error.mean(), stay.mean()]
    table["ratio"] = table["error"] / table["stay"]
    gripper = fields.index("gripper")
    table.loc["gripper", "right"] = np.mean(
        (predicted[1:, gripper] > 0.5)[valid] == (target[1:, gripper] > 0.5)[valid])
    return table
