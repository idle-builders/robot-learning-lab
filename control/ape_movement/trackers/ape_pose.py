"""Joints of apes in a video with OpenApePose's HRNet-W48 (Desai et al., eLife 2023; weights: Zenodo 22989835), trained on six ape species.

    bash control/ape_movement/trackers/ape_pose.sh DIR [CLIP ...]        (always through this script: it locks the model in)

Boxes: one x0 y0 x1 y1 per frame, in pixels; without the file the ape is looked for in the whole picture first. Out: px (frames, 16, 2) and score, averaged over the picture and its mirror image. Left and right are often mixed up.
This file only needs torch, so it runs without network and with nothing but its inputs readable.
"""
import argparse
import json
import struct

import cv2
import numpy as np
import torch
from torch import nn

NAMES = 'nose l_eye r_eye head neck l_shoulder l_elbow l_wrist r_shoulder r_elbow r_wrist hip l_knee l_ankle r_knee r_ankle'.split()
FLIP = [0, 2, 1, 3, 4, 8, 9, 10, 5, 6, 7, 11, 14, 15, 12, 13]
W, H = 192, 256


def cbn(i, o, k=3, s=1, relu=True):
    return [nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o)] + ([nn.ReLU()] if relu else [])


class Block(nn.Module):
    def __init__(self, c, wide=None, inp=None):
        super().__init__()
        inp = inp or c
        out = wide or c
        if wide:
            self.conv1, self.bn1, self.conv2, self.bn2 = nn.Conv2d(inp, c, 1, bias=False), nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
            self.conv3, self.bn3 = nn.Conv2d(c, wide, 1, bias=False), nn.BatchNorm2d(wide)
        else:
            self.conv1, self.bn1, self.conv2, self.bn2 = nn.Conv2d(inp, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.wide = wide
        if inp != out:
            self.downsample = nn.Sequential(*cbn(inp, out, 1, relu=False))

    def forward(self, x):
        y = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        if self.wide:
            y = self.bn3(self.conv3(torch.relu(y)))
        return torch.relu(y + (self.downsample(x) if hasattr(self, 'downsample') else x))


class Fuse(nn.Module):
    """One HRNet module: four blocks per resolution, then every resolution adds up all others."""

    def __init__(self, ch, outs):
        super().__init__()
        self.branches = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(4)]) for c in ch)
        rows = []
        for i in range(outs):
            row = []
            for j, c in enumerate(ch):
                if j > i:
                    row.append(nn.Sequential(*cbn(c, ch[i], 1, relu=False), nn.Upsample(scale_factor=2**(j - i), mode='nearest')))
                elif j == i:
                    row.append(None)
                else:
                    row.append(nn.Sequential(*[nn.Sequential(*cbn(c, ch[i] if k == i - j - 1 else c, 3, 2, relu=k < i - j - 1)) for k in range(i - j)]))
            rows.append(nn.ModuleList([r if r is not None else nn.Identity() for r in row]))
        self.fuse_layers = nn.ModuleList(rows)

    def forward(self, x):
        x = [b(v) for b, v in zip(self.branches, x)]
        return [torch.relu(sum(f(v) for f, v in zip(row, x))) for row in self.fuse_layers]


class HRNet(nn.Module):
    def __init__(self):
        super().__init__()
        c = [48, 96, 192, 384]
        self.conv1, self.bn1, self.conv2, self.bn2 = nn.Conv2d(3, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.Conv2d(64, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64)
        self.layer1 = nn.Sequential(Block(64, 256, 64), *[Block(64, 256, 256) for _ in range(3)])
        down = lambda i, o: nn.Sequential(nn.Sequential(*cbn(i, o, 3, 2)))
        self.transition1 = nn.ModuleList([nn.Sequential(*cbn(256, c[0])), down(256, c[1])])
        self.stage2 = nn.Sequential(Fuse(c[:2], 2))
        self.transition2 = nn.ModuleList([nn.Identity(), nn.Identity(), down(c[1], c[2])])
        self.stage3 = nn.Sequential(*[Fuse(c[:3], 3) for _ in range(4)])
        self.transition3 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity(), down(c[2], c[3])])
        self.stage4 = nn.Sequential(*[Fuse(c, 4) for _ in range(3)])

    def forward(self, x):
        x = self.layer1(torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))))
        x = self.stage2([t(x) for t in self.transition1])
        x = self.stage3([x[0], x[1], self.transition2[2](x[1])])
        return self.stage4([x[0], x[1], x[2], self.transition3[3](x[2])])[0]


class Model(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.backbone, self.head = HRNet(), nn.Conv2d(48, 16, 1)
        with open(path, 'rb') as f:  # safetensors: a JSON table, then plain numbers
            n = struct.unpack('<Q', f.read(8))[0]
            table, raw = json.loads(f.read(n)), f.read()
        state = {}
        for k, v in table.items():
            if k != '__metadata__':
                a = np.frombuffer(raw[v['data_offsets'][0]:v['data_offsets'][1]], dict(F16='<f2', F32='<f4', I64='<i8')[v['dtype']]).reshape(v['shape'])
                state[k] = torch.tensor(a.astype(np.int64 if v['dtype'] == 'I64' else np.float32))
        self.load_state_dict(state, strict=True)
        self.eval()

    def forward(self, x):
        return self.head(self.backbone(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ('weights', 'clip', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--boxes')
    ap.add_argument('--pad', type=float, default=1.25)
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    net, cap = Model(a.weights).to(dev), cv2.VideoCapture(a.clip)
    boxes = np.load(a.boxes) if a.boxes else None
    mean, std = np.array([.485, .456, .406]), np.array([.229, .224, .225])

    def find(im, box, pad):
        x0, y0, x1, y1 = box
        s = max((x1 - x0) / W, (y1 - y0) / H) * pad  # picture pixels per network pixel
        M = np.array([[1 / s, 0, W / 2 - (x0 + x1) / 2 / s], [0, 1 / s, H / 2 - (y0 + y1) / 2 / s]])
        c = (cv2.cvtColor(cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB) / 255 - mean) / std
        t = torch.tensor(np.stack([c, c[:, ::-1]]).transpose(0, 3, 1, 2).copy(), dtype=torch.float32, device=dev)
        with torch.no_grad():
            m = net(t).cpu().numpy()
        m = (m[0] + m[1][FLIP][:, :, ::-1]) / 2
        p, q = [], []
        for g in m:
            j, i = np.unravel_index(g.argmax(), g.shape)
            dx = .25 * np.sign(g[j, min(i + 1, 47)] - g[j, max(i - 1, 0)])
            dy = .25 * np.sign(g[min(j + 1, 63), i] - g[max(j - 1, 0), i])
            p.append([(i + dx) * 4 + 2, (j + dy) * 4 + 2])
            q.append(g[j, i])
        return (np.array(p) - M[:, 2]) * s, np.array(q)

    px, score, box = [], [], None
    while True:
        ok, im = cap.read()
        if not ok or (boxes is not None and len(px) == len(boxes)):
            break
        if boxes is not None:
            p, q = find(im, boxes[len(px)], a.pad)
        else:
            if box is None:
                box = (0, 0, im.shape[1], im.shape[0])
                for _ in range(2):
                    p, q = find(im, box, 1.)
                    box = (*p.min(0), *p.max(0))
            p, q = find(im, box, 1.35)  # the joints span a smaller box than the body
            box = (*p.min(0), *p.max(0))
        px.append(p)
        score.append(q)
    np.savez(a.out, px=np.array(px), score=np.array(score), names=NAMES, size=(int(cap.get(3)), int(cap.get(4))))


if __name__ == '__main__':
    main()
