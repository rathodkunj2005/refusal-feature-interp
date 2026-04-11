import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.common import RESULTS_DIR, ensure_dirs, load_json, save_json, set_seed
from src.logging_utils import log_decision


class SAE(nn.Module):
    def __init__(self, d_model, expansion=8, mean=None, std=None):
        super().__init__()
        hidden = d_model * expansion
        self.encoder = nn.Linear(d_model, hidden)
        self.decoder = nn.Linear(hidden, d_model, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.register_buffer('input_mean', torch.zeros(d_model) if mean is None else torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('input_std', torch.ones(d_model) if std is None else torch.tensor(std, dtype=torch.float32))
        nn.init.xavier_uniform_(self.encoder.weight, gain=0.1)
        nn.init.zeros_(self.encoder.bias)
        nn.init.xavier_uniform_(self.decoder.weight, gain=0.1)

    def normalize(self, x):
        return (x - self.input_mean) / self.input_std

    def denormalize(self, x):
        return x * self.input_std + self.input_mean

    def encode(self, x):
        xn = self.normalize(x)
        return F.relu(self.encoder(xn - self.bias))

    def forward(self, x):
        xn = self.normalize(x)
        z = F.relu(self.encoder(xn - self.bias))
        recon_n = self.decoder(z) + self.bias
        recon = self.denormalize(recon_n)
        return recon, z


def train_one(x_train, x_val, lam, device, epochs=20, lr=3e-4):
    d_model = x_train.shape[1]
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0) + 1e-5
    model = SAE(d_model, mean=mean, std=std).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(TensorDataset(torch.tensor(x_train, dtype=torch.float32)), batch_size=64, shuffle=True)
    best = None
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for (xb,) in train_loader:
            xb = xb.to(device)
            opt.zero_grad()
            recon, z = model(xb)
            recon_loss = F.mse_loss(recon, xb)
            l1 = z.abs().mean()
            loss = recon_loss + lam * l1
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at epoch {epoch+1} lambda {lam}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append((recon_loss.item(), l1.item(), loss.item(), (z>0).float().sum(dim=1).mean().item()))
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(x_val, dtype=torch.float32, device=device)
            recon, z = model(xv)
            mse = F.mse_loss(recon, xv).item()
            l0 = (z > 0).float().sum(dim=1).mean().item()
            ev = 1.0 - mse / float(np.var(x_val) + 1e-8)
        row = {
            'epoch': epoch + 1,
            'train_recon_loss': float(np.mean([x[0] for x in losses])),
            'train_l1': float(np.mean([x[1] for x in losses])),
            'train_total': float(np.mean([x[2] for x in losses])),
            'train_l0': float(np.mean([x[3] for x in losses])),
            'val_recon_loss': float(mse),
            'val_l0': float(l0),
            'explained_variance': float(ev),
        }
        history.append(row)
        if best is None or mse < best['val_recon_loss']:
            best = {**row, 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'mean': mean.tolist(), 'std': std.tolist()}
    return best, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', nargs='*', type=int)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--device', choices=['mps', 'cpu'], default='cpu')
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)
    device = torch.device('mps' if args.device == 'mps' and torch.backends.mps.is_available() else 'cpu')
    meta = load_json(RESULTS_DIR / 'activation_index.json')
    layers = args.layers or meta['selected_layers']
    all_metrics = {}
    for layer in layers:
        arr = np.memmap(RESULTS_DIR / f'activations_{layer}.npy', dtype='float32', mode='r', shape=(meta['n_examples'], 2, meta['hidden_size']))[:, 0, :].copy()
        perm = np.random.permutation(len(arr))
        cut = int(0.8 * len(arr))
        x_train = arr[perm[:cut]]
        x_val = arr[perm[cut:]]
        sweep = {}
        best = None
        best_lam = None
        for lam in [1e-4, 3e-4, 1e-3]:
            try:
                b, hist = train_one(x_train, x_val, lam, device, epochs=args.epochs)
            except FloatingPointError:
                log_decision(f'SAE diverged on layer {layer} lambda {lam} lr 3e-4; retrying with lr 1.5e-4.')
                b, hist = train_one(x_train, x_val, lam, device, epochs=args.epochs, lr=1.5e-4)
            sweep[str(lam)] = {
                'best_val_recon_loss': b['val_recon_loss'],
                'val_l0': b['val_l0'],
                'explained_variance': b['explained_variance'],
                'history': hist,
            }
            if best is None or b['val_recon_loss'] < best['val_recon_loss']:
                best = b
                best_lam = lam
        torch.save({
            'layer': layer,
            'lambda': best_lam,
            'state_dict': best['state_dict'],
            'hidden_size': meta['hidden_size'],
            'expansion': 8,
        }, RESULTS_DIR / f'sae_layer{layer}.pt')
        all_metrics[str(layer)] = {
            'best_lambda': best_lam,
            'best_val_recon_loss': best['val_recon_loss'],
            'val_l0': best['val_l0'],
            'explained_variance': best['explained_variance'],
            'sweep': sweep,
        }
    save_json(RESULTS_DIR / 'sae_metrics.json', all_metrics)
    log_decision(f'SAE training completed on layers {layers} using device {device}.')
    print(json.dumps(all_metrics, indent=2))


if __name__ == '__main__':
    main()
