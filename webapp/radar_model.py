"""RADAR inference for the reader, adapted from DAMO's RADAR_inference/inference_demo.py.

What is DAMO's, unchanged:

* the network (``VisionBranch`` from ``RADAR_inference/dynamic_network_architectures``),
* the organ step of ``RADAR.forward_test_win`` (per window: segment, find the organs that do
  not touch the window's edge, pool their tokens with the learned organ query and project),
* the sliding window (96 x 256 x 384, overlap 0.25), the stitched segmentation and the
  organ-centred crop for organs never wholly inside a window,
* the scoring: softmax over (absent, present) of the organ feature against DAMO's
  precomputed text embeddings, divided by the learned temperature,
* the helpers ``masks_to_boxes_3d``, ``_get_scan_interval`` and ``center_crop``, copied verbatim
  (``test_server.py`` checks that they match DAMO's file).

What the reader changes:

* No BERT. DAMO's ``RADAR`` class also builds a Chinese BERT text encoder, but inference only
  reads precomputed text embeddings (``ckpt/infer_text_embedding_*.pt``). ``RadarVision`` holds
  just the modules inference uses, under the same names, so the checkpoint loads into it
  unchanged (non-strict, as in DAMO's code, with a warning for anything missing). This drops the dependency on
  transformers 4.25 and bert-base-chinese.
* Any device. DAMO's code calls ``.cuda()``; here the device is chosen (CUDA, Apple MPS, CPU),
  and the text embeddings, which DAMO saved on ``cuda:0``, are loaded with ``map_location``.
* Organ features are computed once per scan and then scored against both embedding files
  (DAMO's 146 RAD-CT findings and the 20 findings of the Merlin test set). In DAMO's code an
  organ's feature also comes from the first window that holds it whole and is computed once,
  so the RAD-CT scores are the same as running inference_demo.py.
* The stitched segmentation is ``argmax`` of the summed window probabilities. DAMO divides by
  a per-voxel window count first, which is the same for every class and does not change the
  argmax, so the count map (a second 37-channel volume) is left out to save memory.
* An organ that the segmentation does not find at all is reported as "not found" instead of
  being sent to ``center_crop`` with an empty mask; DAMO's script leaves its scores blank.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "RADAR_inference"))

LABELS = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
ORGANS = [o["key"] for o in LABELS["organs"]]  # DAMO's 36 organs; segmentation label = index + 1
ROI_SIZE = (96, 256, 384)
OVERLAP = 0.25
CHECKPOINT = "checkpoint_radar_pretrain.pth"
TEXT_FILES = {"radct": "infer_text_embedding_radar.pt", "merlin": "infer_text_embedding_merlin.pt"}


def pick_device(requested="auto"):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------------------
# Verbatim from RADAR_inference/inference_demo.py


def masks_to_boxes_3d(masks):
    """Compute the bounding boxes around the provided 3D masks

    The masks should be in format [N, D, H, W] where N is the number of masks, (D, H, W) are the spatial dimensions.

    Returns a [N, 6] tensor, with the boxes in min_x, min_y, min_z, max_x, max_y, max_z format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 6), device=masks.device)

    d, h, w = masks.shape[-3:]

    z = torch.arange(0, d, dtype=torch.float, device=masks.device)
    y = torch.arange(0, h, dtype=torch.float, device=masks.device)
    x = torch.arange(0, w, dtype=torch.float, device=masks.device)

    z, y, x = torch.meshgrid(z, y, x, indexing='ij')

    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1).values
    x_min = x_mask.masked_fill(~masks.bool(), float('inf')).flatten(1).min(-1).values

    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1).values
    y_min = y_mask.masked_fill(~masks.bool(), float('inf')).flatten(1).min(-1).values

    z_mask = (masks * z.unsqueeze(0))
    z_max = z_mask.flatten(1).max(-1).values
    z_min = z_mask.masked_fill(~masks.bool(), float('inf')).flatten(1).min(-1).values

    return torch.stack([x_min, y_min, z_min, x_max, y_max, z_max], dim=1)


def _get_scan_interval(
    image_size: Sequence[int], roi_size: Sequence[int], num_spatial_dims: int, overlap: float
) -> Tuple[int, ...]:
        """
        Compute scan interval according to the image size, roi size and overlap.
        Scan interval will be `int((1 - overlap) * roi_size)`, if interval is 0,
        use 1 instead to make sure sliding window works.

        """
        if len(image_size) != num_spatial_dims:
            raise ValueError("image coord different from spatial dims.")
        if len(roi_size) != num_spatial_dims:
            raise ValueError("roi coord different from spatial dims.")

        scan_interval = []
        for i in range(num_spatial_dims):
            if roi_size[i] == image_size[i]:
                scan_interval.append(int(roi_size[i]))
            else:
                interval = int(roi_size[i] * (1 - overlap))
                scan_interval.append(interval if interval > 0 else 1)
        return tuple(scan_interval)


def center_crop(image, mask, crop_size):
    x_min, y_min, z_min, x_max, y_max, z_max = masks_to_boxes_3d(mask)[0].long()

    crop_d, crop_h, crop_w = max(crop_size[0], z_max - z_min), max(crop_size[1], y_max - y_min), max(crop_size[2], x_max - x_min)

    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    cz = (z_min + z_max) // 2

    d, h, w = image.shape[-3:]

    x_start = max(0, cx - crop_w // 2)
    x_end = min(w, x_start + crop_w)
    if x_end - x_start < crop_w:
        x_start = max(0, x_end - crop_w)

    y_start = max(0, cy - crop_h // 2)
    y_end = min(h, y_start + crop_h)
    if y_end - y_start < crop_h:
        y_start = max(0, y_end - crop_h)

    z_start = max(0, cz - crop_d // 2)
    z_end = min(d, z_start + crop_d)
    if z_end - z_start < crop_d:
        z_start = max(0, z_end - crop_d)

    return image[..., z_start:z_end, y_start:y_end, x_start:x_end], mask[..., z_start:z_end, y_start:y_end, x_start:x_end]


# --------------------------------------------------------------------------------------
# The model


class RadarVision(nn.Module):
    """The parts of DAMO's ``RADAR`` that inference uses, with the same attribute names."""

    def __init__(self, vision_width=256, embed_dim=256):
        super().__init__()
        from dynamic_network_architectures.vision_branch import VisionBranch

        self.visual_encoder = VisionBranch()
        self.temp = nn.Parameter(0.07 * torch.ones([]))
        self.organs = list(ORGANS)
        self.attention = nn.MultiheadAttention(embed_dim=vision_width, num_heads=4, dropout=0.1, batch_first=True)
        self.vision_projs = nn.ModuleList([nn.Linear(vision_width, embed_dim) for _ in range(len(self.organs))])
        self.query_tokens = nn.Parameter(torch.zeros(len(self.organs), vision_width))

    @torch.inference_mode()
    def window_features(self, images, needed, organ_feats, skip_organ=None):
        """DAMO's ``forward_test_win``, stopping at the organ features: for each organ in
        ``needed`` that lies wholly inside the window and has no feature yet, store its
        normalised image feature (1 x 256, on the CPU) in ``organ_feats``. Returns the
        window's segmentation probabilities."""
        seg_probs, seg, image_embeds1, image_embeds2, image_embeds3, organ_token_flags1, organ_token_flags2, organ_token_flags3 = self.visual_encoder(images, None)

        margin = 2
        masks = seg

        for i, (embed1, embed2, embed3, mask) in enumerate(zip(image_embeds1, image_embeds2, image_embeds3, masks)):
            boundaries = []
            for d in range(mask.dim()):
                start_slice = [slice(None)] * mask.dim()
                end_slice = [slice(None)] * mask.dim()

                start_slice[d] = slice(None, margin)
                end_slice[d] = slice(-margin, None)

                boundaries.append(mask[tuple(start_slice)][mask[tuple(start_slice)] > 0])
                boundaries.append(mask[tuple(end_slice)][mask[tuple(end_slice)] > 0])
            boundaries = torch.cat(boundaries)

            boundary_values = boundaries[boundaries > 0].flatten()
            boundary_organs = torch.unique(boundary_values)

            if skip_organ is not None:
                boundary_organs = boundary_organs[boundary_organs != skip_organ + 1]

            organ_ids, organ_counts = torch.unique(mask, return_counts=True)
            organ_ids = organ_ids.long()
            organ_counts = organ_counts[organ_ids != 0]
            organ_ids = organ_ids[organ_ids != 0]

            # organs not touch boundary
            intact_organ_ids = [organ_id for organ_id, organ_count in zip(organ_ids, organ_counts) if organ_id not in boundary_organs]
            intact_organ_ids = torch.tensor(intact_organ_ids, device=masks.device).long()
            intact_organ_ids = intact_organ_ids - 1

            if not len(intact_organ_ids):
                continue

            for organ_id in intact_organ_ids:
                organ_name = self.organs[organ_id.item()]
                if organ_name not in needed:
                    continue

                if organ_name in organ_feats:
                    continue

                tokens1 = organ_token_flags1[i, organ_id, :]
                tokens2 = organ_token_flags2[i, organ_id, :]
                tokens3 = organ_token_flags3[i, organ_id, :]

                query = self.query_tokens[organ_id].unsqueeze(0).unsqueeze(0)
                key1 = embed1[tokens1].unsqueeze(0)
                key2 = embed2[tokens2].unsqueeze(0)
                key3 = embed3[tokens3].unsqueeze(0)

                key = value = torch.cat([key1, key2, key3], dim=1)

                updated_query_token, _ = self.attention(query, key, value)
                updated_query_token = updated_query_token.squeeze(0)

                image_feat = F.normalize(self.vision_projs[organ_id](updated_query_token), dim=-1)

                organ_feats[organ_name] = image_feat.float().cpu()

        return seg_probs


def load_model(ckpt_dir, device, progress=print):
    path = Path(ckpt_dir) / CHECKPOINT
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the weights first: cd download_scripts && "
            f"python download_checkpoints.py --include-patterns {CHECKPOINT}"
        )
    progress("Building RADAR's vision branch")
    model = RadarVision()
    progress(f"Reading {path.name}")
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    own = model.state_dict()
    picked = {k: v for k, v in state.items() if k in own}
    missing = sorted(k for k in own if k not in picked and not k.endswith("num_batches_tracked"))
    if len(missing) > len(own) // 2:
        raise RuntimeError(f"{len(missing)} of {len(own)} weights are not in {path.name} (e.g. {missing[:3]}); is this the RADAR checkpoint?")
    # strict=False as in DAMO's initialize(); a shape mismatch still raises.
    model.load_state_dict(picked, strict=False)
    model.missing_weights = missing
    if missing:
        print(f"WARNING: {len(missing)} weights were not in {path.name} and keep their initial values, "
              f"as they would in DAMO's script: {missing[:5]}")
    del ckpt, state
    return model.eval().to(device)


def load_text_features(ckpt_dir):
    """DAMO's precomputed (absent, present) text embeddings, one 2 x 256 tensor per finding."""
    out = {}
    for name, file in TEXT_FILES.items():
        path = Path(ckpt_dir) / file
        feats = torch.load(str(path), map_location="cpu", weights_only=False)
        out[name] = {k: v.float().cpu() for k, v in feats.items()}
    return out


def score(organ_feats, text_feats, temp):
    """Probability that each finding is present: softmax over (absent, present) of the organ
    feature against the finding's text embeddings, divided by RADAR's temperature."""
    probs = {}
    for key, text_feat in text_feats.items():
        image_feat = organ_feats.get(key.split("_")[0])
        if image_feat is None:
            probs[key] = None
            continue
        logits = image_feat @ text_feat.t() / temp
        probs[key] = float(logits.softmax(-1)[0, 1])
    return probs


# --------------------------------------------------------------------------------------
# One scan


@torch.inference_mode()
def run(model, image_np, device, needed, progress=print):
    """Sliding-window organ features and stitched segmentation for one preprocessed scan.

    ``image_np`` is the (z, y, x) model input from preprocess.py; ``needed`` lists the organs to
    score, in the order DAMO's script meets them (first appearance in its finding list). Returns ``(organ_feats,
    how, segmentation, windows, seconds)``: features on the CPU, how each organ's feature was
    obtained, the stitched 37-class label volume (uint8, same shape as the input) and the
    number of windows."""
    from monai import transforms
    from monai.data.utils import dense_patch_slices

    started = time.time()
    image = torch.from_numpy(np.ascontiguousarray(image_np, dtype=np.float32))[None, None].to(device)
    image_size = list(image.shape[2:])
    scan_interval = _get_scan_interval(image_size, ROI_SIZE, 3, OVERLAP)
    slices = dense_patch_slices(image_size, ROI_SIZE, scan_interval)
    # Order matters for the organ crops below (a crop can also yield other organs' features):
    # DAMO goes through organs in the order of its finding list.
    needed = list(dict.fromkeys(needed))

    organ_feats, how = {}, {}
    full_mask = torch.zeros((1, 37) + tuple(image_size), device=device)
    for n, win_slice in enumerate(slices):
        progress(f"Reading window {n + 1} of {len(slices)} on {device}")
        index = (slice(0, 1), slice(None)) + tuple(win_slice)
        window = image[index]
        before = set(organ_feats)
        seg_prob = model.window_features(window, needed, organ_feats)
        for organ in set(organ_feats) - before:
            how[organ] = "window"
        full_mask[index] += F.interpolate(seg_prob, size=window.shape[2:], mode="trilinear")
        del seg_prob
    if device == "cuda":
        torch.cuda.empty_cache()

    stitched = full_mask.argmax(1).unsqueeze(0)  # (1, 1, z, y, x), as DAMO's stitched_mask
    del full_mask
    present = set(int(v) for v in torch.unique(stitched).tolist())

    pad_func = transforms.DivisiblePadd(keys=["image", "label"], k=32, mode="constant", constant_values=0, method="end")
    for organ in needed:
        if organ in organ_feats:
            continue
        organ_id = ORGANS.index(organ)
        if organ_id + 1 not in present:
            how[organ] = "not found"
            continue
        progress(f"Reading a crop around the {LABELS['organs'][organ_id]['label'].lower()}")
        window_patch, window_mask = center_crop(image, torch.eq(stitched, organ_id + 1), crop_size=ROI_SIZE)
        window_mask = window_mask.float()
        window_mask[window_mask == 1] = organ_id + 1
        pad_data = pad_func({"image": window_patch[0], "label": window_mask[0]})
        before = set(organ_feats)
        patch = pad_data["image"]
        patch = patch.as_tensor() if hasattr(patch, "as_tensor") else torch.as_tensor(patch)
        model.window_features(patch[None], needed, organ_feats, skip_organ=organ_id)
        for other in set(organ_feats) - before:
            how[other] = "organ crop"
        if organ not in organ_feats:
            how[organ] = "not scored"

    seg = stitched[0, 0].to(torch.uint8).cpu().numpy()
    return organ_feats, how, seg, len(slices), time.time() - started
