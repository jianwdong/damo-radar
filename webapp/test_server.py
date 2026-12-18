"""Tests for the RADAR reader that need no model weights.

Run with:  python -m pytest webapp

* labels.json still matches DAMO's scripts, and radar_model.py's copies of DAMO's helpers
  are verbatim;
* scans are rewritten in the orientation DAMO's code expects (LAS) whatever their storage;
* the numpy preprocessing equals DAMO's MONAI preprocessing (skipped without torch and monai);
* the model input is shown the right way round and placed correctly on the original scan;
* the whole API, in mock mode.

check_demo.py compares the real model with DAMO's own output for its demo case.
"""

import ast
import gzip
import json
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import make_labels  # noqa: E402
from preprocess import preprocess, write_radar_nifti  # noqa: E402

DAMO_DEMO = REPO / "RADAR_inference" / "inference_demo.py"


def have_torch_monai():
    try:
        import monai  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------------------------
# Fidelity to DAMO's code


def test_labels_match_damo_scripts():
    assert make_labels.build(REPO) == json.loads((HERE / "labels.json").read_text(encoding="utf-8"))


def _functions(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return {n.name: ast.dump(n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


@pytest.mark.parametrize("name", ["masks_to_boxes_3d", "_get_scan_interval", "center_crop"])
def test_helpers_are_verbatim(name):
    assert _functions(HERE / "radar_model.py")[name] == _functions(DAMO_DEMO)[name]


def test_model_keeps_damos_constants():
    """Window size, overlap and organ list as in inference_demo.py."""
    src = DAMO_DEMO.read_text(encoding="utf-8")
    assert "roi_size = (96, 256, 384)" in src and "overlap = 0.25" in src
    assert "spatial_size=(96, 256, 384)" in src and "ref_spacing = (1.0, 1.0, 5.0)" in src
    assert "image[image > 400] = 400" in src and "image[image < -300] = -300" in src
    assert "extend_d = 5" in src and "extend_hw = 20" in src
    model_src = (HERE / "radar_model.py").read_text(encoding="utf-8")
    assert "ROI_SIZE = (96, 256, 384)" in model_src and "OVERLAP = 0.25" in model_src


# --------------------------------------------------------------------------------------
# Orientation and preprocessing

SHAPE = (60, 50, 24)  # x, y, z voxels of the phantom
SPACING = (0.8, 0.8, 2.5)


def phantom_las():
    """HU volume in LAS order (x: right->left, y: posterior->anterior, z: inferior->superior),
    with a dense marker at the patient's left, anterior, superior corner of the body."""
    vol = np.full(SHAPE, -1000, dtype=np.int16)
    vol[10:50, 8:42, :] = 40
    vol[38:46, 30:38, 16:21] = 700
    return vol


def las_affine(origin=(100.0, -60.0, -200.0)):
    a = np.diag([-SPACING[0], SPACING[1], SPACING[2], 1.0])
    a[:3, 3] = origin
    return a


def save(vol, affine, path):
    nib.save(nib.Nifti1Image(vol, affine), str(path))


def stored(order):
    """The phantom stored in another axis order and direction, with a matching affine."""
    vol, aff = phantom_las(), las_affine()
    start = nib.orientations.axcodes2ornt(("L", "A", "S"))
    target = nib.orientations.axcodes2ornt(order)
    t = nib.orientations.ornt_transform(start, target)
    return nib.orientations.apply_orientation(vol, t), aff @ nib.orientations.inv_ornt_aff(t, vol.shape)


@pytest.mark.parametrize("order", [("L", "A", "S"), ("R", "A", "S"), ("L", "P", "S"), ("L", "P", "I"), ("S", "A", "L")])
def test_rewritten_in_las_whatever_the_storage(order, tmp_path):
    vol, aff = stored(order)
    save(vol, aff, tmp_path / "in.nii")
    true_affine = write_radar_nifti(tmp_path / "in.nii", tmp_path / "out.nii")
    out = nib.load(str(tmp_path / "out.nii"))
    assert nib.aff2axcodes(out.affine) == ("L", "A", "S")
    assert np.array_equal(np.asarray(out.dataobj), phantom_las())
    assert np.allclose(np.abs(np.diag(out.affine)[:3]), SPACING)
    assert np.allclose(true_affine, las_affine())


@pytest.mark.skipif(not have_torch_monai(), reason="needs torch and monai")
@pytest.mark.parametrize("spacing", [(0.703125, 0.703125, 1.25), (0.8, 0.8, 2.5), (1.0, 1.0, 5.0)])
def test_numpy_preprocessing_equals_damos_monai(spacing, tmp_path):
    rng = np.random.default_rng(0)
    vol = phantom_las().astype(np.float32) + rng.normal(0, 30, SHAPE).astype(np.float32)
    vol = np.clip(np.rint(vol), -1024, 3000).astype(np.int16)
    a = np.diag([-spacing[0], spacing[1], spacing[2], 1.0])
    save(vol, a, tmp_path / "v.nii")
    m = preprocess(tmp_path / "v.nii", "monai")
    n = preprocess(tmp_path / "v.nii", "numpy")
    assert m.image.shape == n.image.shape
    assert (m.crop_lo, m.crop_hi, m.resized_shape) == (n.crop_lo, n.crop_hi, n.resized_shape)
    assert np.allclose(m.image, n.image, atol=2e-4)
    assert m.vmin == pytest.approx(n.vmin) and m.vmax == pytest.approx(n.vmax)


def test_preprocessing_shapes_and_geometry(tmp_path):
    save(phantom_las(), las_affine(), tmp_path / "v.nii")
    p = preprocess(tmp_path / "v.nii", "numpy")
    # 60 x 0.8 mm -> 48, 50 x 0.8 -> 40, 24 x 2.5 -> 12; DAMO's target size is (x, y, z).
    assert p.resized_shape == (48, 40, 12)
    assert p.image.shape == (96, 256, 384)  # padded to the window size
    assert p.spacing_zyx == pytest.approx((5.0, 1.0, 1.0))
    # Model voxel (x, y, z) = (0, 0, 0) is the first resized voxel: source position 0.5 * 1.25 - 0.5.
    m = p.model_to_las()
    assert m[:3, 3] == pytest.approx([(p.crop_lo[2] + 0.5) * 1.25 - 0.5, (p.crop_lo[1] + 0.5) * 1.25 - 0.5, (p.crop_lo[0] + 0.5) * 2 - 0.5])


# --------------------------------------------------------------------------------------
# The API in mock mode

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402


@pytest.fixture()
def client():
    engine = server.Engine("auto", True, REPO / "ckpt")
    engine.load()
    store = server.CaseStore(tempfile.mkdtemp())
    with TestClient(server.create_app(engine, store)) as c:
        yield c


def upload(client, path, name):
    with open(path, "rb") as fh:
        r = client.post("/api/cases", files=[("files", (name, fh, "application/octet-stream"))])
    assert r.status_code == 200, r.text
    return r.json()


def body_phantom():
    """1 x 1 x 5 mm LAS volume (no resampling): body x 50..149, y 60..139, all slices; marker
    at the left, anterior, superior part of the body."""
    vol = np.full((200, 200, 40), -1000, dtype=np.int16)
    vol[50:150, 60:140, :] = 40
    vol[120:140, 110:130, 30:36] = 300
    return vol


def test_api_mock_end_to_end(client, tmp_path):
    vol, aff = body_phantom(), np.diag([-1.0, 1.0, 5.0, 1.0])
    # Store it the way convert.py stores DICOM (columns R->L, rows A->P) to exercise the reorientation.
    t = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("L", "A", "S")), nib.orientations.axcodes2ornt(("L", "P", "S")))
    stored_vol = nib.orientations.apply_orientation(vol, t)
    stored_aff = aff @ nib.orientations.inv_ornt_aff(t, vol.shape)
    save(stored_vol, stored_aff, tmp_path / "ct.nii.gz")
    case = upload(client, tmp_path / "ct.nii.gz", "ct.nii.gz")
    cid = case["id"]

    r = client.get(f"/api/cases/{cid}/crop")
    assert r.status_code == 200
    z, y, x = map(int, r.headers["X-Shape"].split(","))
    crop = np.frombuffer(r.content, dtype="<i2").reshape(z, y, x)
    assert (z, y, x) == (96, 256, 384)
    assert r.headers["X-Spacing"] == "5.0000,1.0000,1.0000"
    # DAMO's crop: x 30..169, y 40..159 (max + 20 is exclusive), z 0..40 (clamped).
    assert r.headers["X-Data"] == "40,119,139"
    # Viewer order is LPS: the marker (left, anterior, superior) sits at high z, at the anterior
    # (low y) side of the scan data and at high x. DAMO pads y at its end, which is anterior, so
    # in the viewer the padding comes first: rows 0..136, then 119 rows of scan data.
    mz, my, mx = np.argwhere(crop >= 250).mean(axis=0)
    assert mz > 25 and 137 <= my < 137 + 119 / 2 and 139 / 2 < mx < 139
    assert crop.min() == -300 and crop.max() == 300

    info = client.get(f"/api/cases/{cid}/original").json()
    # LAS x and the viewer's LPS x both run towards the patient's left; only y is reversed.
    assert info["outline"] == [0.0, 40.0, 41.0, 160.0, 30.0, 169.0]

    res = client.post(f"/api/cases/{cid}/analyze").json()
    assert res["mock"] and len(res["radct"]) == 146 and len(res["merlin"]) == 21 and len(res["organs"]) == 36
    gb = res["merlin"][-1]
    assert gb["key"] == server.GALLBLADDER_ABSENT and gb["absent"] == (gb["seg_voxels"] < 1000)
    found = [o for o in res["organs"] if o["voxels"]]
    assert found and all(o["centre"] is not None for o in found)

    r = client.get(f"/api/cases/{cid}/segmentation")
    seg = np.frombuffer(r.content, dtype=np.uint8).reshape(z, y, x)
    liver = next(o for o in res["organs"] if o["key"] == "肝")
    assert (seg == liver["id"]).sum() == liver["voxels"]
    cz, cy, cx = np.argwhere(seg == liver["id"]).mean(axis=0)
    assert [cz, cy, cx] == pytest.approx(liver["centre"], abs=0.11)

    csv_text = client.get(f"/api/cases/{cid}/download/csv").content.decode("utf-8-sig")
    header, row = csv_text.strip().splitlines()
    assert header.startswith("file_name,主动脉_主动脉夹层 (Aorta_Aortic dissection)") and len(row.split(",")) == 147

    # The model input and segmentation NIfTIs share world coordinates with the original scan.
    for kind in ("input", "segmentation"):
        r = client.get(f"/api/cases/{cid}/download/{kind}")
        assert r.status_code == 200
        (tmp_path / f"{kind}.nii.gz").write_bytes(r.content)
    img = nib.load(str(tmp_path / "input.nii.gz"))
    marker_world = (aff @ np.r_[np.argwhere(vol >= 250).mean(axis=0), 1])[:3]
    data = np.asarray(img.dataobj)
    marker_model = np.argwhere(data >= 250).mean(axis=0)
    assert (img.affine @ np.r_[marker_model, 1])[:3] == pytest.approx(marker_world, abs=0.6)
    assert nib.load(str(tmp_path / "segmentation.nii.gz")).shape == data.shape

    assert client.delete(f"/api/cases/{cid}").json() == {"ok": True}
    assert client.get(f"/api/cases/{cid}/crop").status_code == 404


def test_api_rejects_empty_and_non_ct(client, tmp_path):
    assert client.post("/api/cases", files=[]).status_code in (400, 422)
    (tmp_path / "notes.txt").write_text("hello")
    with open(tmp_path / "notes.txt", "rb") as fh:
        r = client.post("/api/cases", files=[("files", ("notes.txt", fh, "text/plain"))])
    assert r.status_code == 422


def test_demo_case(client):
    if not server.DEMO_CASE.exists():
        pytest.skip("DAMO's demo case is not in this copy of the repository")
    r = client.post("/api/demo")
    assert r.status_code == 200
    assert r.json()["volume"]["shape"] == [512, 512, 368]
