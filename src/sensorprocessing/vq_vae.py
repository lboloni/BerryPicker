"""Single-view autoencoder with a shared codebook for grouped image latents.

Options against the collapse of the codebook (PLAN-BP-001-vq-vae-collapse.md in Lotzi-Projects); their
defaults keep the original model:
- code_distance: euclidean, or cosine (codes and vectors L2-normalized, ViT-VQGAN)
- codebook_update: loss, or ema (each code follows the running mean of its vectors, VQ-VAE-2; the codebook
  is then not trained by the optimizer, and the codebook term leaves the loss)
- codebook_init: normal (nn.Embedding), or kmeans of the vectors of the first kmeans_batches batches
- dead_code_reset: a code unused during an epoch is replaced by a random vector of the next batch
- codebook_weight_decay: the weight decay of the codebook (null: that of the network)
"""

import torch
from torch import nn
from torch.nn import functional as F

from .conv_vae_neo import ConvAutoencoderBase, train_autoencoder


def kmeans(vectors, count, iterations, cosine):
    """count centers of vectors [n, d], started from randomly chosen vectors; a center without vectors
    stays where it is."""
    centers = vectors[torch.randperm(len(vectors), device=vectors.device)[:count]].clone()
    for _ in range(iterations):
        ids = (vectors @ centers.T).argmax(1) if cosine else torch.cdist(vectors, centers).argmin(1)
        sums = torch.zeros_like(centers).index_add_(0, ids, vectors)
        counts = torch.bincount(ids, minlength=count)
        filled = counts > 0
        centers[filled] = sums[filled] / counts[filled, None]
        if cosine:
            centers = F.normalize(centers, dim=-1)
    return centers


class VQVAE(ConvAutoencoderBase):
    def _build_latent(self, exp):
        self.num_groups = exp["num_codes_per_image"]
        self.projection = nn.Linear(self.flatten_size, self.latent_size)
        self.codebook = nn.Embedding(exp["codebook_size"], self.latent_size // self.num_groups)
        self.cosine = exp.get("code_distance", "euclidean") == "cosine"
        self.ema = exp.get("codebook_update", "loss") == "ema"
        self.kmeans_batches = exp.get("kmeans_batches", 10) if exp.get("codebook_init", "normal") == "kmeans" else 0
        self.kmeans_iterations = exp.get("kmeans_iterations", 20)
        self.dead_code_reset = exp.get("dead_code_reset", False)
        self.ema_decay = exp.get("ema_decay", 0.99)
        # the buffers exist only with their option, so the checkpoints of the original model still load
        if self.ema:
            self.codebook.weight.requires_grad_(False)
            self.register_buffer("ema_count", torch.ones(exp["codebook_size"]))
            self.register_buffer("ema_sum", self.codebook.weight.detach().clone())
        if self.kmeans_batches:
            self.register_buffer("initialized", torch.tensor(False))
            self.kmeans_vectors = []
        self.used = torch.zeros(exp["codebook_size"], dtype=torch.bool)
        self.steps = 0
        self.reset_pending = None

    def weights(self):
        return F.normalize(self.codebook.weight, dim=-1) if self.cosine else self.codebook.weight

    def quantize(self, images):
        """Return projected vectors, nearest embeddings, and their IDs per group."""
        features = self.encoder(images).flatten(1)
        vectors = self.projection(features).reshape(
            len(images), self.num_groups, self.codebook.embedding_dim
        )
        if self.cosine:
            vectors = F.normalize(vectors, dim=-1)
        if self.training:
            self.before_lookup(vectors.detach().reshape(-1, vectors.shape[-1]))
        weights = self.weights()
        if self.cosine:
            ids = (vectors @ weights.T).argmax(dim=-1)
        else:
            # The squared norm of each query is constant across candidate codes.
            distances = weights.square().sum(1) - 2 * (vectors @ weights.T)
            ids = distances.argmin(dim=-1)
        if self.training:
            self.after_lookup(vectors.detach().reshape(-1, vectors.shape[-1]), ids.flatten())
        return vectors, F.embedding(ids, weights), ids

    @torch.no_grad()
    def set_codes(self, rows, values):
        self.codebook.weight[rows] = values
        if self.ema:
            self.ema_sum[rows] = values
            self.ema_count[rows] = 1.0

    @torch.no_grad()
    def before_lookup(self, flat):
        if self.kmeans_batches and not self.initialized:
            self.kmeans_vectors.append(flat)
            if len(self.kmeans_vectors) == self.kmeans_batches:
                data = torch.cat(self.kmeans_vectors)
                self.set_codes(slice(None), kmeans(data, self.codebook.num_embeddings, self.kmeans_iterations, self.cosine))
                self.initialized.fill_(True)
                self.kmeans_vectors = []
        if self.reset_pending is not None:
            rows = self.reset_pending
            self.set_codes(rows, flat[torch.randint(len(flat), (len(rows),), device=flat.device)])
            self.reset_pending = None

    @torch.no_grad()
    def after_lookup(self, flat, ids):
        self.used[ids.unique().cpu()] = True
        self.steps += 1
        if self.ema:
            counts = torch.bincount(ids, minlength=self.codebook.num_embeddings).float()
            sums = torch.zeros_like(self.ema_sum).index_add_(0, ids, flat)
            self.ema_count.mul_(self.ema_decay).add_(counts, alpha=1 - self.ema_decay)
            self.ema_sum.mul_(self.ema_decay).add_(sums, alpha=1 - self.ema_decay)
            # Laplace smoothing of the counts, as in VQ-VAE-2
            total = self.ema_count.sum()
            smoothed = (self.ema_count + 1e-5) / (total + self.codebook.num_embeddings * 1e-5) * total
            self.codebook.weight.copy_(self.ema_sum / smoothed[:, None])

    def train(self, mode=True):
        """training_step calls train() at the start of every epoch: the end of the last one."""
        if mode and self.steps > 0:
            print(f"VQ-VAE: {int(self.used.sum())} of {len(self.used)} codes used in the last epoch", flush=True)
            if self.dead_code_reset and not self.used.all():
                self.reset_pending = torch.nonzero(~self.used).flatten().to(self.codebook.weight.device)
            self.used[:] = False
            self.steps = 0
        return super().train(mode)

    def encode(self, images):
        _, embeddings, _ = self.quantize(images)
        return embeddings.flatten(1)

    def forward(self, images):
        vectors, embeddings, ids = self.quantize(images)
        straight_through = vectors + (embeddings - vectors).detach()
        return self.decode(straight_through.flatten(1)), vectors, embeddings, ids


class VQVAELoss(nn.Module):
    def __init__(self, exp):
        super().__init__()
        self.commitment_weight = exp["commitment_weight"]
        self.codebook_term = exp.get("codebook_update", "loss") == "loss"

    def forward(self, output, images):
        reconstruction, vectors, embeddings, _ = output
        loss = F.mse_loss(reconstruction, images)
        if self.codebook_term:
            loss = loss + F.mse_loss(embeddings, vectors.detach())
        return loss + self.commitment_weight * F.mse_loss(vectors, embeddings.detach())


def train(exp, *, epochs=None):
    return train_autoencoder(exp, VQVAE, VQVAELoss, epochs=epochs)
