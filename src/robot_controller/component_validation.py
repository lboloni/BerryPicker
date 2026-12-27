"""Small problems with a known answer, which show whether the LSTM and the MDN
learn what the robot controllers need from them: to remember, and to predict a
distribution. Run and shown by Validate_Components.ipynb."""

import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, Normal

from behavior_cloning.mdn import MDN, mdn_loss
from exp_run_config import Config
from robot_controller.rcco_lstm import create_core
from robot_controller.rcco_mdn import RCCO_MDN


Config.PROJECTNAME = "BerryPicker"

# The sizes of the components in the controllers of the WidowX
LSTM = {"architecture": "plain", "input_size": 256, "hidden_size": 128,
        "num_layers": 2}
MDN_128_5 = {"input_dim": 128, "hidden_size": 32, "num_gaussians": 5}

LEARNING_RATE = 0.001


def _device():
    return Config().runtime["device"]


def _train(model, loss_function, updates):
    """Train the model on new random data in every update. Returns the losses."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses = []
    for _ in range(updates):
        optimizer.zero_grad()
        loss = loss_function()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).cpu()


# LSTM: remember the first input

def memory_problem(count, noise_steps, input_size):
    """Sequences whose first input is all 0 or all 1, followed by noise_steps
    inputs of noise. Returns the sequences and the first inputs [count, 1]."""
    answers = torch.randint(0, 2, (count, 1), device=_device()).float()
    sequences = torch.randn(
        count, noise_steps + 1, input_size, device=_device())
    sequences[:, 0] = answers
    return sequences, answers


def validate_memory(exp, noise_steps, updates, only_last_input=False,
                    batch_size=64):
    """Train an LSTM and a linear layer to say at the end of the sequence what
    the first input was. Returns the losses, and the fraction of 1000 new
    sequences with the right answer."""
    core = create_core(exp).to(_device())
    linear = nn.Linear(exp["hidden_size"], 1).to(_device())

    def predict(sequences):
        if only_last_input:
            sequences = sequences[:, -1:]
        return linear(core(sequences)[0][:, -1])

    def loss():
        sequences, answers = memory_problem(
            batch_size, noise_steps, exp["input_size"])
        return nn.functional.binary_cross_entropy_with_logits(
            predict(sequences), answers)

    losses = _train(nn.ModuleList([core, linear]), loss, updates)
    with torch.no_grad():
        sequences, answers = memory_problem(
            1000, noise_steps, exp["input_size"])
        correct = (predict(sequences) > 0) == (answers > 0.5)
    return losses, correct.float().mean().item()


# MDN: learn a distribution. The input is always the same.

def mixture(means, sigmas, weights):
    """The true distribution of the targets: a mixture of Gaussians."""
    means, sigmas, weights = (
        torch.tensor(values, device=_device())
        for values in (means, sigmas, weights))
    return MixtureSameFamily(Categorical(weights), Normal(means, sigmas))


def sample_one_value(distribution):
    return lambda count: distribution.sample((count, 1))


def sample_pair(count):
    """Two action values that belong together: (0.2, 0.2) or (0.8, 0.8)."""
    both = 0.2 + 0.6 * torch.randint(0, 2, (count, 1), device=_device())
    return both + 0.02 * torch.randn(count, 2, device=_device())


def _features(count):
    return torch.ones(count, MDN_128_5["input_dim"], device=_device())


def train_mdn(sample_targets, updates, output_dim=1, batch_size=256):
    """Returns the MDN trained on the targets, and its losses."""
    mdn = MDN({**MDN_128_5, "output_dim": output_dim}).to(_device())
    losses = _train(
        mdn, lambda: mdn_loss(sample_targets(batch_size),
                              *mdn(_features(batch_size))), updates)
    return mdn, losses


def train_linear(sample_targets, updates, batch_size=256):
    """The linear layer of the controllers without an MDN, trained on the same
    targets. Returns its answer."""
    linear = nn.Sequential(
        nn.Linear(MDN_128_5["input_dim"], 1), nn.Sigmoid()).to(_device())
    _train(linear, lambda: nn.functional.mse_loss(
        linear(_features(batch_size)), sample_targets(batch_size)), updates)
    return linear(_features(1)).item()


def predicted_mixture(mdn):
    """The distribution which the MDN predicts for the first action value."""
    with torch.no_grad():
        mu, sigma, pi = (values[0, 0] for values in mdn(_features(1)))
    return MixtureSameFamily(Categorical(pi), Normal(mu, sigma))


def weight_above(predicted, value):
    """The sum of the weights of the Gaussians with their mean above value."""
    means = predicted.component_distribution.loc
    return predicted.mixture_distribution.probs[means > value].sum().item()


def log_likelihoods(distribution, predicted, count=10000):
    """The mean log-likelihood of new targets in the true and in the predicted
    distribution."""
    targets = distribution.sample((count,))
    return (distribution.log_prob(targets).mean().item(),
            predicted.log_prob(targets).mean().item())


def choose_actions(mdn, action_selection, count=10000):
    """The actions [count, output_dim] which the MDN component chooses."""
    component = RCCO_MDN(
        {**MDN_128_5, "output_dim": mdn.output_dim,
         "action_selection": action_selection}, load_state=False)
    component.model = mdn
    component.set_input("h", _features(count))
    component.propagate()
    return component.outputs["a"]
