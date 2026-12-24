"""Track a single ape's 2D joints through a video clip: detector -> SAM 2.1 mask track -> two pose models per frame.

Step 2 of the movement set (owner 2026-12-24): joints from generated ape footage (.cache/work/ape-video/flow). Per clip:
1. YOLOX-m (COCO, multiclass) finds the animal in the first frames (largest person/animal box);
2. SAM 2.1 base+ propagates that box as a mask through every frame, giving a tight box through rolls and spins;
3. on each box, RTMPose-x body7-halpe26 (human, 26 joints incl. both hips, heels and toes) and ViTPose-b APT-36K
   (animal, 17 joints) estimate 2D keypoints with confidences.
Writes <clip>.npz (boxes, mask areas, both keypoint sets and scores) and <clip>-overlay.mp4 (both skeletons drawn).
Runs in .venv-pose (rtmlib, onnxruntime, torch MPS, sam2); weights cache in ~/.cache/rtmlib and .cache/models.

    .venv-pose/bin/python control/wbc/agility/ape_track.py --clips A.mp4 [B.mp4 ...] --out DIR
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SAM_CKPT = ROOT / '.cache/models/sam2.1_hiera_base_plus.pt'
SAM_CFG = 'configs/sam2.1/sam2.1_hiera_b+.yaml'
DET = 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx'
RTM = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/'
       'rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip')
VIT = 'https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/onnx/apt36k/vitpose-b-apt36k.onnx'
# COCO classes that a generated ape may be labelled as: person, and the animals
ANIMALISH = {0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
HALPE26 = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist',
           'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle', 'head', 'neck', 'hip',
           'l_big_toe', 'r_big_toe', 'l_small_toe', 'r_small_toe', 'l_heel', 'r_heel']
HALPE_BONES = [(0, 17), (17, 18), (18, 5), (18, 6), (5, 7), (7, 9), (6, 8), (8, 10), (18, 19), (19, 11), (19, 12),
               (11, 13), (13, 15), (12, 14), (14, 16), (15, 24), (15, 20), (16, 25), (16, 21)]
APT17 = ['l_eye', 'r_eye', 'nose', 'neck', 'root_of_tail', 'l_shoulder', 'l_elbow', 'l_front_paw', 'r_shoulder',
         'r_elbow', 'r_front_paw', 'l_hip', 'l_knee', 'l_back_paw', 'r_hip', 'r_knee', 'r_back_paw']
APT_BONES = [(2, 3), (3, 5), (5, 6), (6, 7), (3, 8), (8, 9), (9, 10), (3, 4), (4, 11), (11, 12), (12, 13), (4, 14),
             (14, 15), (15, 16)]


def first_box(det, frames):
    """Largest person/animal box in the first frames that have one (x0, y0, x1, y1)."""
    for i in range(0, min(len(frames), 48), 6):
        boxes, cls = det(cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))
        if len(boxes):
            keep = [b for b, c in zip(boxes, cls) if int(c) in ANIMALISH] or list(boxes)
            b = max(keep, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            return i, np.asarray(b, float)
    return None, None


def sam_track(frames, start, box, device):
    """Mask per frame from a box prompt on frame `start`, propagated forward and backward."""
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(SAM_CFG, str(SAM_CKPT), device=device)
    tmp = Path(tempfile.mkdtemp(prefix='apetrack-'))
    try:
        for i, f in enumerate(frames):
            cv2.imwrite(str(tmp / f'{i:05d}.jpg'), cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        with torch.inference_mode():
            state = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True)
            pred.add_new_points_or_box(state, frame_idx=start, obj_id=1, box=box)
            masks = {}
            for rev in (False, True):
                for fi, _, logits in pred.propagate_in_video(state, start_frame_idx=start, reverse=rev):
                    masks[fi] = (logits[0, 0] > 0).cpu().numpy()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return [masks.get(i) for i in range(len(frames))]


def mask_box(m, pad=.12):
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    return np.array([x0 - pad * w, y0 - pad * h, x1 + pad * w, y1 + pad * h], float)


def draw(img, kp, sc, bones, colour, thr=.3):
    for a, b in bones:
        if sc[a] > thr and sc[b] > thr:
            cv2.line(img, tuple(map(int, kp[a])), tuple(map(int, kp[b])), colour, 3, cv2.LINE_AA)
    for p, s in zip(kp, sc):
        if s > thr:
            cv2.circle(img, tuple(map(int, p)), 4, colour, -1, cv2.LINE_AA)


def track(path, out, det, rtm, vit, device):
    frames = [f for f in imageio.get_reader(path)]
    start, box = first_box(det, frames)
    if box is None:
        return dict(clip=path.name, error='no animal found in the first 2 s')
    masks = sam_track(frames, start, box, device)
    T = len(frames)
    boxes = np.full((T, 4), np.nan)
    area = np.zeros(T)
    kr, sr = np.zeros((T, 26, 2)), np.zeros((T, 26))
    kv, sv = np.zeros((T, 17, 2)), np.zeros((T, 17))
    prev = box
    for i, f in enumerate(frames):
        b = mask_box(masks[i]) if masks[i] is not None else None
        b = prev if b is None else b
        prev, boxes[i] = b, b
        area[i] = 0 if masks[i] is None else masks[i].sum()
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        k, s = rtm(bgr, [b.tolist()])
        kr[i], sr[i] = k[0], s[0]
        k, s = vit(bgr, [b.tolist()])
        kv[i], sv[i] = k[0], s[0]
    np.savez_compressed(out / f'{path.stem}.npz', boxes=boxes, mask_area=area, rtm_kp=kr, rtm_score=sr, vit_kp=kv,
                        vit_score=sv, fps=24., size=np.array(frames[0].shape[:2]))
    w = imageio.get_writer(out / f'{path.stem}-overlay.mp4', fps=24, codec='libx264', quality=6, macro_block_size=8)
    for i, f in enumerate(frames):
        img = np.ascontiguousarray(f.copy())
        if masks[i] is not None:
            img[masks[i]] = (.65 * img[masks[i]] + .35 * np.array([60, 160, 255])).astype(np.uint8)
        draw(img, kr[i], sr[i], HALPE_BONES, (255, 80, 40))  # human model: orange
        draw(img, kv[i], sv[i], APT_BONES, (40, 220, 120))  # animal model: green
        w.append_data(cv2.resize(img, (960, 540)))
    w.close()
    return dict(clip=path.name, frames=T, start=int(start), rtm_mean_score=float(sr.mean()), vit_mean_score=float(sv.mean()),
                mask_empty=int(sum(m is None or m.sum() < 50 for m in masks)))


def main():
    from rtmlib import YOLOX, RTMPose, ViTPose
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--clips', nargs='+', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    det = YOLOX(DET, model_input_size=(640, 640), det_mode='multiclass', score_thr=.3)
    rtm = RTMPose(RTM, model_input_size=(288, 384))
    vit = ViTPose(VIT, model_input_size=(192, 256))
    for c in a.clips:
        print(track(c, a.out, det, rtm, vit, device), flush=True)


if __name__ == '__main__':
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    main()
