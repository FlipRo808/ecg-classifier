"""1D ResNet for 12-lead ECGs.

Input: (batch, 12 leads, n_samples). Output: one logit per class (multi-label,
so an ECG can be both MI and CD at the same time).
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1, kernel=7, dropout=0.2):
        super().__init__()
        pad = kernel // 2
        self.main = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, stride, pad, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel, 1, pad, bias=False),
            nn.BatchNorm1d(c_out),
        )
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride, bias=False),
                nn.BatchNorm1d(c_out),
            )
        else:
            self.skip = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


class ECGResNet(nn.Module):
    def __init__(self, n_classes, n_leads=12, widths=(64, 128, 192, 256), dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], 15, 2, 7, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
        )
        layers, c = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers += [ResBlock(c, w, stride, dropout=dropout), ResBlock(w, w, 1, dropout=dropout)]
            c = w
        self.blocks = nn.Sequential(*layers)
        # average + max pooling over time, then a small classifier head
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(2 * c, n_classes),
        )

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.head(x)
