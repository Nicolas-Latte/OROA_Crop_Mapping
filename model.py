"""Pixel-wise temporal model: a bidirectional LSTM reads the time series of each pixel.

There is no spatial convolution: a pixel is classified from its own history only.

    (B, T*C, H, W) → (B*H*W, T, C+1) → LSTM → head → (B, 2, H, W)
"""
import torch
import torch.nn as nn


class PixelLSTM(nn.Module):
    def __init__(self, n_steps, n_bands, hidden_dim=128, n_layers=2, n_classes=2):
        super().__init__()
        self.n_steps, self.n_bands, self.hidden_dim = n_steps, n_bands, hidden_dim
        self.rnn = nn.LSTM(n_bands + 1, hidden_dim, n_layers, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                                  nn.Linear(hidden_dim, n_classes))

    def forward(self, x):
        B, _, H, W = x.shape
        T, C = self.n_steps, self.n_bands
        x = x.view(B, T, C, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)     # one sequence per pixel

        # position of the time step (0 → 1), so that it stays known when a step is hidden
        position = torch.linspace(0.0, 1.0, T, device=x.device, dtype=x.dtype)
        x = torch.cat([x, position[None, :, None].expand(B * H * W, T, 1)], dim=-1)

        out, _ = self.rnn(x)                                                          # (B*H*W, T, 2*hidden)
        # state after reading the whole series in each direction
        features = torch.cat([out[:, -1, :self.hidden_dim], out[:, 0, self.hidden_dim:]], dim=-1)
        return self.head(features).view(B, H, W, -1).permute(0, 3, 1, 2)
