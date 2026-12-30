"""Occlusion maps: which places of the image change the latent."""

import torch


@torch.no_grad()
def occlusion_map(encode, image, spread, side=32, step=16):
    """[k, k]: the size of the change of the latent when a gray square covers the image there.
    image: [3, 256, 256], uint8; spread: of every latent value over the training part."""
    device = spread.device
    image = image.to(device).float() / 255
    starts = range(0, 256 - side + 1, step)
    covered = image.repeat(len(starts) ** 2, 1, 1, 1)
    for k, (row, column) in enumerate((r, c) for r in starts for c in starts):
        covered[k, :, row:row + side, column:column + side] = 0.5
    z = torch.cat([encode(batch) for batch in covered.split(64)])
    change = ((z - encode(image[None])) / spread).norm(dim=1)
    return change.reshape(len(starts), len(starts)).cpu().numpy()
