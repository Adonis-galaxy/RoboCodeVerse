"""ArtFlowNet (FlowBot3D-style): per-point articulation flow from a partial point cloud, and its training.

Model: DGCNN segmentation-style (3 EdgeConv blocks on k-NN graphs + global max feature) → per-point 3-vector.
Input points are centred and scaled to unit radius; flows are already unit-normalised per sample (data.py).
Loss: MSE on all points + (1 - cosine) on moving points.

    python flownet.py train <npz list> --out <ckpt.pt> [--epochs 40] [--bs 16]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K_NN = 20


def knn(x: torch.Tensor, k: int) -> torch.Tensor:          # x [B, C, N] -> idx [B, N, k]
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    return (-xx - inner - xx.transpose(2, 1)).topk(k=k, dim=-1)[1]


def edge_features(x: torch.Tensor, k: int) -> torch.Tensor:  # [B, C, N] -> [B, 2C, N, k]
    B, C, N = x.shape
    idx = (knn(x, k) + torch.arange(B, device=x.device).view(-1, 1, 1) * N).view(-1)
    xt = x.transpose(2, 1).contiguous()
    nb = xt.view(B * N, -1)[idx].view(B, N, k, C)
    ce = xt.view(B, N, 1, C).expand(-1, -1, k, -1)
    return torch.cat([nb - ce, ce], dim=3).permute(0, 3, 1, 2).contiguous()


class ArtFlowNet(nn.Module):
    def __init__(self, k: int = K_NN):
        super().__init__()
        self.k = k

        def conv2(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

        def conv1(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(0.2))
        self.e1, self.e2, self.e3 = conv2(6, 64), conv2(128, 64), conv2(128, 64)
        self.glob = conv1(192, 512)
        self.head = nn.Sequential(conv1(192 + 512, 256), conv1(256, 128), nn.Conv1d(128, 3, 1))

    def forward(self, pts: torch.Tensor) -> torch.Tensor:   # [B, N, 3] -> [B, N, 3]
        x = pts.transpose(1, 2)
        x1 = self.e1(edge_features(x, self.k)).max(dim=-1)[0]
        x2 = self.e2(edge_features(x1, self.k)).max(dim=-1)[0]
        x3 = self.e3(edge_features(x2, self.k)).max(dim=-1)[0]
        loc = torch.cat([x1, x2, x3], dim=1)
        g = self.glob(loc).max(dim=-1, keepdim=True)[0].expand(-1, -1, loc.shape[-1])
        return self.head(torch.cat([loc, g], dim=1)).transpose(1, 2)


def normalise(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    c = pts.mean(axis=0)
    r = float(np.linalg.norm(pts - c, axis=1).max()) or 1.0
    return (pts - c) / r, c, r


def loss_fn(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, gt)
    mov = gt.norm(dim=-1) > 1e-6
    cos = (1 - F.cosine_similarity(pred[mov], gt[mov], dim=-1)).mean() if mov.any() else pred.sum() * 0
    return mse + 0.5 * cos


def load_samples(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    P, Fl = [], []
    for f in files:
        d = np.load(f)
        for p, fl in zip(d["points"], d["flow"]):
            P.append(normalise(p)[0].astype(np.float32))
            Fl.append(fl)
    return np.stack(P), np.stack(Fl)


def train(files: list[str], out: Path, epochs: int, bs: int, lr: float, seed: int) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    P, Fl = load_samples(files)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = ArtFlowNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(P)
    hist = []
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            p = torch.from_numpy(P[b]).to(dev)
            g = torch.from_numpy(Fl[b]).to(dev)
            th = torch.rand(len(b), device=dev) * 0.6 - 0.3        # small yaw augmentation (rotate both)
            cs, sn = torch.cos(th), torch.sin(th)
            Rz = torch.zeros(len(b), 3, 3, device=dev)
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cs, -sn, sn, cs, 1
            p, g = p @ Rz.transpose(1, 2), g @ Rz.transpose(1, 2)
            loss = loss_fn(net(p), g)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        sched.step()
        hist.append(round(tot / max(n, 1), 4))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "samples": n, "files": len(files), "hist": hist}, out)
    return {"samples": n, "files": len(files), "final_loss": hist[-1] if hist else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("files", type=Path, help="text file: one npz per line")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    files = [x for x in args.files.read_text().split() if x]
    print(json.dumps(train(files, args.out, args.epochs, args.bs, args.lr, args.seed)), flush=True)


if __name__ == "__main__":
    main()
