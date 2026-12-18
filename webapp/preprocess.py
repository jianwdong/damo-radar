"""RADAR's input preprocessing, as in DAMO's RADAR_inference/inference_demo.py (class DataFolder).

DAMO's steps, unchanged:

1. ``LoadImaged`` (channel first). The voxel size is read from the absolute diagonal of the affine.
2. ``Resized`` (trilinear) to ``[int(h * sy), int(w * sx), int(d * sz / 5)]``, i.e. 1 x 1 x 5 mm.
   DAMO scales array axis 0 by the y spacing and axis 1 by the x spacing; with square pixels,
   as in practically every CT, that is the same as scaling each axis by its own spacing.
3. ``Transposed`` to (channel, z, y, x).
4. HU clipped to -300..400, then min-max scaled to 0..1.
5. Cropped to the bounding box of non-zero voxels (everything above -300 HU, so the body and
   the table) plus 5 slices and 20 pixels of margin.
6. ``SpatialPadd`` at the end of each axis to at least 96 x 256 x 384.

DAMO runs this on the NIfTI files of the Merlin dataset (and its demo case), which are stored
in LAS order (array axis 0 runs right to left, axis 1 posterior to anterior, axis 2 inferior
to superior), and does no reorientation. The reader therefore first writes every scan in that
order, with a diagonal affine holding the true voxel sizes (``write_radar_nifti``), and then
runs DAMO's steps on that file.

``preprocess(path, backend="monai")`` runs DAMO's MONAI calls; this is what the model gets.
``backend="numpy"`` is the same arithmetic in numpy (trilinear resizing written out the way
PyTorch computes it), used only when PyTorch and MONAI are not installed, e.g. to look at the
model input in mock mode. ``test_server.py`` checks that the two agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np

REF_SPACING = (1.0, 1.0, 5.0)  # x, y, z in mm
HU_MIN, HU_MAX = -300.0, 400.0
EXTEND_D, EXTEND_HW = 5, 20
ROI_SIZE = (96, 256, 384)  # z, y, x: DAMO's pad size and sliding-window size
MAX_SIZE = 1000  # DAMO skips a case with any axis over 1000 voxels after this preprocessing
LAS = ("L", "A", "S")


class PreprocessError(ValueError):
    pass


@dataclass
class Prepared:
    """The model input and where it came from.

    ``image`` is (z, y, x) float32 in 0..1, exactly as DAMO passes it to the network (without
    the leading batch and channel axes). Indices into it are "model voxels"; ``crop_lo`` and
    ``crop_hi`` give the part that holds scan data (the rest is padding), in resized voxels.
    """

    image: np.ndarray
    las_shape: tuple[int, int, int]  # x, y, z of the LAS volume
    las_spacing: tuple[float, float, float]  # x, y, z in mm, as DAMO reads them
    resized_shape: tuple[int, int, int]  # x, y, z after Resized (DAMO's target_size)
    crop_lo: tuple[int, int, int]  # z, y, x in resized voxels
    crop_hi: tuple[int, int, int]
    vmin: float  # HU of 0.0 and 1.0 in the scaled image
    vmax: float
    backend: str

    @property
    def spacing_zyx(self):
        """Physical voxel size of the model input in mm (z, y, x), about 5 x 1 x 1."""
        n = self.las_shape
        s = self.las_spacing
        r = self.resized_shape
        return (n[2] * s[2] / r[2], n[1] * s[1] / r[1], n[0] * s[0] / r[0])

    def hu(self):
        """The model input in HU (clipped to -300..400; padding reads as the lowest value)."""
        return self.image * np.float32(self.vmax - self.vmin) + np.float32(self.vmin)

    def model_to_las(self):
        """4 x 4 matrix taking (x, y, z) model-voxel indices to LAS-volume voxel indices.

        Trilinear resizing without corner alignment maps resized voxel i to source position
        (i + 0.5) * n / n' - 0.5; the crop adds its offset first."""
        m = np.eye(4)
        for ax_las, ax_model in ((0, 2), (1, 1), (2, 0)):
            r = self.las_shape[ax_las] / self.resized_shape[ax_las]
            m[ax_las, ax_las] = r
            m[ax_las, 3] = (self.crop_lo[ax_model] + 0.5) * r - 0.5
        return m


# --------------------------------------------------------------------------------------
# Writing the scan in the orientation DAMO's code expects


def write_radar_nifti(volume_path, out_path):
    """Write the converted scan in LAS order with a diagonal affine (true voxel sizes).

    Returns the LAS voxel-to-world affine of the scan (with any obliquity), used to place the
    model input on the original scan."""
    img = nib.load(str(volume_path), mmap="r")
    arr = np.asanyarray(img.dataobj)
    start = nib.orientations.io_orientation(img.affine)
    to_las = nib.orientations.ornt_transform(start, nib.orientations.axcodes2ornt(LAS))
    data = nib.orientations.apply_orientation(arr, to_las)
    affine = img.affine @ nib.orientations.inv_ornt_aff(to_las, arr.shape)
    spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    if data.dtype.kind in "iu" and data.dtype.itemsize <= 2:
        data = data.astype(np.int16)
    elif data.dtype.kind in "iu":
        data = np.clip(data, -32768, 32767).astype(np.int16)
    else:
        data = data.astype(np.float32)
    diag = np.diag([-spacing[0], spacing[1], spacing[2], 1.0])
    diag[:3, 3] = affine[:3, 3]
    out = nib.Nifti1Image(np.ascontiguousarray(data), diag)
    out.set_qform(diag, code=1)
    out.set_sform(diag, code=1)
    out.header.set_xyzt_units("mm")
    nib.save(out, str(out_path))
    return affine


# --------------------------------------------------------------------------------------
# DAMO's preprocessing


def preprocess(path, backend="auto"):
    if backend == "auto":
        try:
            import monai  # noqa: F401
            import torch  # noqa: F401

            backend = "monai"
        except ImportError:
            backend = "numpy"
    run = _monai if backend == "monai" else _numpy
    return run(str(path))


def _target_size(shape, spacing):
    # inference_demo.py: scale = [spacing[i] / ref_spacing[i]]; [int(h * scale[1]), int(w * scale[0]), int(d * scale[2])]
    h, w, d = shape
    scale = [spacing[i] / REF_SPACING[i] for i in range(3)]
    return [int(h * scale[1]), int(w * scale[0]), int(d * scale[2])]


def _crop_bounds(first_channel):
    """DAMO's non-zero bounding box with margins, as (min_dhw, max_dhw)."""
    roi_coords = np.nonzero(first_channel)
    if not len(roi_coords[0]):
        raise PreprocessError("The scan has no voxels above -300 HU, so there is nothing for RADAR to read.")
    min_dhw = np.min(roi_coords, axis=1)
    max_dhw = np.max(roi_coords, axis=1)
    min_dhw = np.maximum(min_dhw - np.array([EXTEND_D, EXTEND_HW, EXTEND_HW]), 0)
    max_dhw = np.minimum(max_dhw + np.array([EXTEND_D, EXTEND_HW, EXTEND_HW]), np.array(first_channel.shape))
    return tuple(int(v) for v in min_dhw), tuple(int(v) for v in max_dhw)


def _check_size(shape):
    if any(n > MAX_SIZE for n in shape):
        raise PreprocessError(
            f"After resampling to 1 x 1 x 5 mm the scan is {' x '.join(map(str, shape))} voxels; "
            f"DAMO's code skips any scan over {MAX_SIZE} voxels along an axis."
        )


def _monai(path):
    """DAMO's DataFolder.__getitem__, line for line, plus bookkeeping for the viewer."""
    from monai import transforms

    res = transforms.LoadImaged(keys=["image"], image_only=False, ensure_channel_first=True)({"image": path})
    image = res["image"]
    meta = res.get("image_meta_dict")
    affine = meta["affine"] if meta is not None else image.affine
    spacing = (abs(affine[0, 0].item()), abs(affine[1, 1].item()), abs(affine[2, 2].item()))
    _, h, w, d = image.shape
    target_size = _target_size((h, w, d), spacing)
    if min(target_size) < 1:
        raise PreprocessError("The scan is too small to resample to 1 x 1 x 5 mm.")

    trans = transforms.Compose(
        [
            transforms.Resized(spatial_size=target_size, keys=["image"], mode="trilinear"),
            transforms.Transposed(keys=["image"], indices=(0, 3, 2, 1)),
        ]
    )
    image = trans(res)["image"]
    image[image > HU_MAX] = HU_MAX
    image[image < HU_MIN] = HU_MIN
    vmin, vmax = float(image.min()), float(image.max())
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)

    (z0, y0, x0), (z1, y1, x1) = _crop_bounds(image[0].cpu().numpy())
    cropped = image[:, z0:z1, y0:y1, x0:x1]
    pad = transforms.SpatialPadd(keys=["image"], spatial_size=ROI_SIZE, mode="constant", constant_values=0, method="end")
    padded = pad({"image": cropped})["image"]
    out = padded.as_tensor()[0].float().numpy() if hasattr(padded, "as_tensor") else np.asarray(padded)[0]
    _check_size(out.shape)
    return Prepared(
        np.ascontiguousarray(out, dtype=np.float32), (h, w, d), spacing, tuple(target_size),
        (z0, y0, x0), (z1, y1, x1), vmin, vmax, "monai",
    )


def _resize_axis(arr, axis, out_n):
    """1-D linear resampling as PyTorch's interpolate does it with align_corners=False
    (trilinear resizing is this applied along each axis in turn)."""
    n = arr.shape[axis]
    if out_n == n:
        return arr
    scale = np.float32(n / out_n)
    src = (np.arange(out_n, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5)
    src = np.maximum(src, 0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    lam = (src - i0).astype(np.float32)
    shape = [1] * arr.ndim
    shape[axis] = out_n
    lam = lam.reshape(shape)
    a = np.take(arr, i0, axis=axis)
    b = np.take(arr, i1, axis=axis)
    return a * (np.float32(1) - lam) + b * lam


def _numpy(path):
    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    affine = img.affine
    spacing = (abs(float(affine[0, 0])), abs(float(affine[1, 1])), abs(float(affine[2, 2])))
    h, w, d = data.shape
    target_size = _target_size((h, w, d), spacing)
    if min(target_size) < 1:
        raise PreprocessError("The scan is too small to resample to 1 x 1 x 5 mm.")
    for axis in (2, 0, 1):  # slices first: it shrinks the array most
        data = _resize_axis(data, axis, target_size[axis])
    image = np.ascontiguousarray(data.transpose(2, 1, 0))
    np.clip(image, HU_MIN, HU_MAX, out=image)
    vmin, vmax = float(image.min()), float(image.max())
    image = (image - np.float32(vmin)) / (np.float32(vmax) - np.float32(vmin) + np.float32(1e-8))

    (z0, y0, x0), (z1, y1, x1) = _crop_bounds(image)
    cropped = image[z0:z1, y0:y1, x0:x1]
    out_shape = [max(n, r) for n, r in zip(cropped.shape, ROI_SIZE)]
    out = np.zeros(out_shape, dtype=np.float32)
    out[: cropped.shape[0], : cropped.shape[1], : cropped.shape[2]] = cropped
    _check_size(out.shape)
    return Prepared(out, (h, w, d), spacing, tuple(target_size), (z0, y0, x0), (z1, y1, x1), vmin, vmax, "numpy")
