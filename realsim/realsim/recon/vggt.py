"""VGGT (Meta, CVPR 2025): feed-forward cameras + depth, up to scale.

Not metric: alignment needs a reference length (`--table-height` or `--known-length`). Needs a CUDA
GPU and `pip install git+https://github.com/facebookresearch/vggt`. Not exercised by CPU tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from realsim.recon.base import Backend, Reconstruction


class VGGTBackend(Backend):
    name = "vggt"
    metric = False

    def __init__(self, checkpoint: str = "facebook/VGGT-1B", device: str = "cuda"):
        self.checkpoint = checkpoint
        self.device = device

    def reconstruct(self, frame_paths: list[Path]) -> Reconstruction:
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        model = VGGT.from_pretrained(self.checkpoint).to(self.device).eval()
        images = load_and_preprocess_images([str(p) for p in frame_paths]).to(self.device)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            preds = model(images[None])
        extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])

        w2c = extri[0].float().cpu().numpy()                     # (N, 3, 4) world-to-cam
        poses = np.tile(np.eye(4), (len(w2c), 1, 1))
        poses[:, :3, :4] = w2c
        poses = np.linalg.inv(poses)
        rgb = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        depth = preds["depth"][0, ..., 0].float().cpu().numpy().astype(np.float32)
        conf = preds["depth_conf"][0].float().cpu().numpy().astype(np.float32)
        return Reconstruction(images=rgb, K=intri[0].float().cpu().numpy(), cam_to_world=poses, depth=depth,
                              conf=conf, frame_files=[p.name for p in frame_paths], metric=False,
                              backend=self.name)
