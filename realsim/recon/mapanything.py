"""MapAnything (Meta, 3DV 2026): feed-forward metric reconstruction from unposed images.

Default backend: it predicts metric scale, so the scene comes out in metres without a reference
length. Needs a CUDA GPU and `pip install git+https://github.com/facebookresearch/map-anything`.
Not exercised by this repo's CPU tests; the oracle backend stands in for it there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from realsim.recon.base import Backend, Reconstruction


class MapAnythingBackend(Backend):
    name = "mapanything"
    metric = True

    def __init__(self, checkpoint: str = "facebook/map-anything", device: str = "cuda",
                 memory_efficient: bool = True):
        self.checkpoint = checkpoint
        self.device = device
        self.memory_efficient = memory_efficient

    def reconstruct(self, frame_paths: list[Path]) -> Reconstruction:
        import torch
        from mapanything.models import MapAnything
        from mapanything.utils.image import load_images

        model = MapAnything.from_pretrained(self.checkpoint).to(self.device).eval()
        views = load_images([str(p) for p in frame_paths])
        with torch.no_grad():
            preds = model.infer(views, memory_efficient_inference=self.memory_efficient, use_amp=True,
                                amp_dtype="bf16", apply_mask=True, mask_edges=True,
                                apply_confidence_mask=False)

        images, Ks, poses, depths, confs = [], [], [], [], []
        for pred in preds:
            images.append((pred["img_no_norm"][0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
            Ks.append(pred["intrinsics"][0].cpu().numpy())
            poses.append(pred["camera_poses"][0].cpu().numpy())        # cam-to-world, OpenCV
            depth = pred["depth_z"][0].squeeze(-1).cpu().float().numpy()
            mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
            depths.append(np.where(mask, depth, 0.0).astype(np.float32))
            confs.append(pred["conf"][0].cpu().float().numpy())
        return Reconstruction(images=np.stack(images), K=np.stack(Ks), cam_to_world=np.stack(poses),
                              depth=np.stack(depths), conf=np.stack(confs),
                              frame_files=[p.name for p in frame_paths], metric=True, backend=self.name)
