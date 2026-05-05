"""TopK sparse autoencoder. Replaces ReLU+L1 with hard top-k activation
so L0 is exactly k regardless of optimization. Reports the explained-variance
vs L0 Pareto frontier across k values.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.common import RESULTS_DIR, ensure_dirs, load_json, save_json, set_seed
from src.logging_utils import log_decision


class TopKSAE(nn.Module):
    def __init__(self, d_model, expansion=8, k=64, mean=None, std=None):
        super().__init__()
        hidden = d_model * expansion
        self.k = k
        self.encoder = nn.Linear(d_model, hidden)
        self.decoder = nn.Linear(hidden, d_model, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.register_buffer(
            'input_mean',
            torch.zeros(d_model) if mean is None else torch.tensor(mean, dtype=torch.float32),
        )
        self.register_buffer(
            'input_std',
            torch.ones(d_model) if std is None else torch.tensor(std, dtype=torch.float32),
        )
        nn.init.kaiming_uniform_(self.encoder.weight, a=5 ** 0.5)
        nn.init.zeros_(self.encoder.bias)
        # Tied init: decoder = encoder^T then column-normalized.
        with torch.no_grad():
            self.decoder.weight.copy_(self.encoder.weight.t())
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)

    def normalize(self, x):
        return (x - self.input_mean) / self.input_std

    def denormalize(self, x):
        return x * self.input_std + self.input_mean

    def encode(self, x):
        xn = self.normalize(x)
        pre = self.encoder(xn - self.bias)
        return self._topk(pre)

    def _topk(self, pre):
        vals, idx = torch.topk(pre, self.k, dim=-1)
        vals = F.relu(vals)
        z = torch.zeros_like(pre).scatter_(-1, idx, vals)
        return z

    def forward(self, x):
        xn = self.normalize(x)
        pre = self.encoder(xn - self.bias)
        z = self._topk(pre)
        recon_n = self.decoder(z) + self.bias
        recon = self.denormalize(recon_n)
        return recon, z


def normalize_decoder_(model):
    with torch.no_grad():
        norms = model.decoder.weight.norm(dim=0, keepdim=True) + 1e-8
        model.decoder.weight.div_(norms)


def train_one(x_train, x_val, k, device, epochs=30, lr=3e-4, batch_size=64):
    d_model = x_train.shape[1]
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0) + 1e-5
    model = TopKSAE(d_model, k=k, mean=mean, std=std).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(torch.tensor(x_train, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True,
    )
    history = []
    best = None
    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, z = model(xb)
            loss = F.mse_loss(recon, xb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at epoch {epoch+1} k {k}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            normalize_decoder_(model)
            epoch_losses.append((loss.item(), (z > 0).float().sum(dim=1).mean().item()))

        model.eval()
        with torch.no_grad():
            xv = torch.tensor(x_val, dtype=torch.float32, device=device)
            recon, z = model(xv)
            mse = F.mse_loss(recon, xv).item()
            l0 = (z > 0).float().sum(dim=1).mean().item()
            ev = 1.0 - mse / float(np.var(x_val) + 1e-8)
        row = {
            'epoch': epoch + 1,
            'train_recon_loss': float(np.mean([x[0] for x in epoch_losses])),
            'train_l0': float(np.mean([x[1] for x in epoch_losses])),
            'val_recon_loss': float(mse),
            'val_l0': float(l0),
            'explained_variance': float(ev),
        }
        history.append(row)
        if best is None or mse < best['val_recon_loss']:
            best = {
                **row,
                'state_dict': {k_: v.detach().cpu() for k_, v in model.state_dict().items()},
                'mean': mean.tolist(),
                'std': std.tolist(),
                'k': k,
            }
    return best, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', nargs='*', type=int, default=[12, 18])
    ap.add_argument('--ks', nargs='*', type=int, default=[32, 64, 128, 256])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--device', choices=['mps', 'cpu'], default='cpu')
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)
    device = torch.device('mps' if args.device == 'mps' and torch.backends.mps.is_available() else 'cpu')
    meta = load_json(RESULTS_DIR / 'activation_index.json')
    all_metrics = {}
    for layer in args.layers:
        arr = np.memmap(
            RESULTS_DIR / f'activations_{layer}.npy', dtype='float32', mode='r',
            shape=(meta['n_examples'], 2, meta['hidden_size']),
        )[:, 0, :].copy()
        perm = np.random.permutation(len(arr))
        cut = int(0.8 * len(arr))
        x_train = arr[perm[:cut]]
        x_val = arr[perm[cut:]]
        per_k = {}
        best_overall = None
        best_k = None
        for k in args.ks:
            b, hist = train_one(x_train, x_val, k, device, epochs=args.epochs)
            per_k[str(k)] = {
                'val_recon_loss': b['val_recon_loss'],
                'val_l0': b['val_l0'],
                'explained_variance': b['explained_variance'],
                'history': hist,
            }
            if best_overall is None or b['explained_variance'] > best_overall['explained_variance']:
                best_overall = b
                best_k = k
        assert best_overall is not None and best_k is not None
        # Save the highest-EV checkpoint (typically largest k).
        torch.save({
            'layer': layer,
            'k': best_k,
            'state_dict': best_overall['state_dict'],
            'hidden_size': meta['hidden_size'],
            'expansion': 8,
            'sae_type': 'topk',
        }, RESULTS_DIR / f'sae_topk_layer{layer}.pt')
        all_metrics[str(layer)] = {
            'best_k': best_k,
            'best_val_recon_loss': best_overall['val_recon_loss'],
            'best_val_l0': best_overall['val_l0'],
            'best_explained_variance': best_overall['explained_variance'],
            'per_k': per_k,
        }
    save_json(RESULTS_DIR / 'topk_sae_metrics.json', all_metrics)
    log_decision(f'TopK SAE training completed on layers {args.layers} ks {args.ks} device {device}.')
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_k'} for k, v in all_metrics.items()}, indent=2))


if __name__ == '__main__':
    main()
