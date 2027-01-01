"""Check the assignment and gradient paths specific to vector quantization."""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
from torch.nn import functional as F

from sensorprocessing.vq_vae import VQVAE, VQVAELoss, kmeans


def test_group_assignments_and_training_gradients():
    exp = dict(image_size=[16, 16], latent_size=8, base_channels=4,
               num_codes_per_image=4, codebook_size=16, commitment_weight=0.25)
    model = VQVAE(exp)
    images = torch.rand(3, 3, 16, 16)
    output = model(images)
    reconstruction, vectors, embeddings, ids = output
    distances = (vectors.unsqueeze(2) - model.codebook.weight).square().sum(-1)
    assert ids.shape == (3, 4)
    assert torch.equal(ids, distances.argmin(2))
    assert torch.equal(model.encode(images), embeddings.flatten(1))

    reconstruction.mean().backward(retain_graph=True)
    assert model.projection.weight.grad.abs().sum() > 0
    assert model.codebook.weight.grad is None

    model.zero_grad()
    VQVAELoss(exp)(output, images).backward()
    assert model.codebook.weight.grad.abs().sum() > 0


EXP = dict(image_size=[16, 16], latent_size=8, base_channels=4, num_codes_per_image=4, codebook_size=16,
           commitment_weight=0.25)


def test_default_options_give_the_original_latents_and_loss():
    torch.manual_seed(0)
    model, images = VQVAE(EXP), torch.rand(3, 3, 16, 16)
    for mode in (False, True):
        model.train(mode)
        output = model(images)
        reconstruction, vectors, embeddings, ids = output
        weights = model.codebook.weight
        original = (weights.square().sum(1) - 2 * (vectors @ weights.T)).argmin(-1)
        assert torch.equal(ids, original) and torch.equal(embeddings, model.codebook(original))
        loss = (F.mse_loss(reconstruction, images) + F.mse_loss(embeddings, vectors.detach())
                + 0.25 * F.mse_loss(vectors, embeddings.detach()))
        assert VQVAELoss(EXP)(output, images) == loss


def test_kmeans_puts_the_codes_where_the_data_is():
    # two groups: from any two starting points the centers end at their means (with more groups, k-means can
    # end in a local minimum)
    torch.manual_seed(0)
    means = torch.tensor([[0.0, 0.0], [10.0, 10.0]])
    data = (means[:, None] + 0.1 * torch.randn(2, 50, 2)).reshape(-1, 2)
    centers = kmeans(data, 2, 20, cosine=False)
    assert torch.cdist(means, centers).min(1).values.max() < 0.1
    centers = kmeans(F.normalize(data[50:], dim=-1), 1, 20, cosine=True)
    assert torch.allclose(centers, F.normalize(means[1:], dim=-1), atol=0.01)


def test_kmeans_start_of_the_codebook():
    torch.manual_seed(0)
    model = VQVAE(EXP | dict(codebook_init="kmeans", kmeans_batches=2, kmeans_iterations=5)).train()
    before = model.codebook.weight.clone()
    model(torch.rand(8, 3, 16, 16))
    assert torch.equal(model.codebook.weight, before) and not model.initialized
    model(torch.rand(8, 3, 16, 16))
    assert not torch.equal(model.codebook.weight, before) and model.initialized


def test_reset_replaces_exactly_the_unused_codes():
    torch.manual_seed(0)
    model = VQVAE(EXP | dict(dead_code_reset=True)).train()
    model(torch.rand(2, 3, 16, 16))
    used = model.used.clone()
    assert not used.all()
    before = model.codebook.weight.clone()
    model.train()  # the start of the next epoch
    _, vectors, _, _ = model(torch.rand(2, 3, 16, 16))
    changed = (model.codebook.weight != before).any(1)
    assert torch.equal(changed, ~used)
    flat = vectors.detach().reshape(-1, vectors.shape[-1])
    assert all((flat == code).all(1).any() for code in model.codebook.weight[~used])


def test_ema_moves_a_code_toward_the_mean_of_its_vectors():
    torch.manual_seed(0)
    model = VQVAE(EXP | dict(codebook_update="ema", ema_decay=0.9)).train()
    assert not model.codebook.weight.requires_grad
    images = torch.rand(4, 3, 16, 16)
    _, vectors, _, ids = model(images)
    code = ids[0, 0]
    mean = vectors.detach()[ids == code].mean(0)
    distances = []
    for _ in range(5):
        distances.append(float((model.codebook.weight[code] - mean).norm()))
        model(images)
    assert all(a > b for a, b in zip(distances, distances[1:]))


def test_cosine_picks_the_code_of_the_largest_cosine():
    torch.manual_seed(0)
    model = VQVAE(EXP | dict(code_distance="cosine")).eval()
    _, vectors, embeddings, ids = model(torch.rand(3, 3, 16, 16))
    cosines = F.normalize(vectors, dim=-1) @ F.normalize(model.codebook.weight, dim=-1).T
    assert torch.equal(ids, cosines.argmax(-1))
    assert torch.allclose(embeddings.norm(dim=-1), torch.ones(3, 4))
