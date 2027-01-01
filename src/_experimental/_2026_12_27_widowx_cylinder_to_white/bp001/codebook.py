"""The use of the codebook of a VQ-VAE, from its latents: the codes used, in all and at each place, the
perplexity of their use (exp of its entropy: the number of codes when they are used equally, 1 when one
is used), and the number of different latents."""

import numpy as np
import torch


def codebook_use(latents, places):
    """latents [n, places * size], the codes one after the other. One value for each metric."""
    codes = latents.reshape(len(latents), places, -1)
    _, ids, counts = torch.unique(codes.reshape(-1, codes.shape[-1]), dim=0, return_inverse=True, return_counts=True)
    p = counts.double() / counts.sum()
    ids = ids.reshape(len(latents), places)
    return {"images": len(latents), "codes used": len(counts),
            "codes used at each place": ", ".join(str(len(ids[:, k].unique())) for k in range(places)),
            "perplexity": float(torch.exp(-(p * p.log()).sum())),
            "different latents": len(torch.unique(latents, dim=0))}


def codebook_table(latents_of, places):
    """latents_of: name of the data set -> latents. A table with one line for each data set."""
    import pandas as pd
    return pd.DataFrame([{"data": name, **codebook_use(latents, places)} for name, latents in latents_of.items()])
