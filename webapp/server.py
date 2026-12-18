"""Drag-and-drop web front end for RADAR, DAMO Academy's generalist abdominal CT model.

    python webapp/server.py            # loads RADAR, serves http://127.0.0.1:7863
    python webapp/server.py --mock     # real conversion and preprocessing, made-up results

Uploads (DICOM, zip, NIfTI, JPEG/PNG stacks) are converted to a CT volume in HU, written in
the orientation DAMO's code expects and run through DAMO's own preprocessing. RADAR then
segments 36 structures, builds one feature per organ and scores DAMO's 146 RAD-CT findings
and the 20 findings of the Merlin test set. Nothing leaves the machine running this server.
"""

from __future__ import annotations

import os

# Let operations that Apple's MPS backend lacks (some 3D ops) fall back to the CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import atexit  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import uuid  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import mock  # noqa: E402
from convert import ConversionError, InputFile, JpegOptions, build_volume, expand_zips  # noqa: E402
from preprocess import ROI_SIZE, PreprocessError, preprocess, write_radar_nifti  # noqa: E402

STATIC_DIR = HERE / "static"
LABELS = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
ORGAN_KEYS = [o["key"] for o in LABELS["organs"]]
MAX_CASES = 4
MAX_UPLOAD_FILES = 20000

# Organs to score, in the order DAMO's script meets them: first appearance in the RAD-CT finding
# list, then the one extra organ of the Merlin set (lumbar spine).
NEEDED_ORGANS = list(dict.fromkeys([f["organ"] for f in LABELS["radct"]] + [f["organ"] for f in LABELS["merlin"]]))

# inference_merlin_testset.py / calc_metrics_merlin_testset.py: "surgically absent gallbladder"
# comes from the segmentation; fewer than 1,000 gallbladder voxels (at 1 x 1 x 5 mm) means absent.
GALLBLADDER_ABSENT = "胆囊_术后胆囊缺失"
GALLBLADDER_LABEL = ORGAN_KEYS.index("胆囊") + 1
GALLBLADDER_MIN_VOXELS = 1000
AORTA_LABEL = ORGAN_KEYS.index("主动脉") + 1
UNENHANCED_AORTA_HU = 100  # below this the aorta looks unopacified

DEMO_CASE = REPO / "data" / "demo_cases" / "AC423ccbe.nii.gz"


# --------------------------------------------------------------------------------------
# Model


class Engine:
    """Holds RADAR and runs one scan at a time."""

    def __init__(self, device, mock_mode, ckpt_dir):
        self.requested = device
        self.device = device
        self.mock = mock_mode
        self.ckpt_dir = Path(ckpt_dir)
        self.state, self.detail = "loading", "Loading RADAR"
        self.activity = ""
        self.backend = "numpy"
        self.model = self.text = self.temp = self.rm = None
        self.lock = threading.Lock()
        self.busy = False

    def _set_detail(self, text):
        self.detail = text

    def load(self):
        try:
            try:
                import monai  # noqa: F401
                import torch  # noqa: F401

                self.backend = "monai"
            except ImportError:
                if not self.mock:
                    raise
                self.backend = "numpy"
            if self.mock:
                if self.backend == "monai":
                    from radar_model import pick_device

                    self.device = pick_device(self.requested)
                else:
                    self.device = "cpu"
                self.state = "ready"
                self.detail = "Mock mode: preprocessing is real, organ masks and scores are made up"
                return
            import radar_model

            self.rm = radar_model
            self.device = radar_model.pick_device(self.requested)
            self.model = radar_model.load_model(self.ckpt_dir, self.device, self._set_detail)
            self.detail = "Reading DAMO's text embeddings"
            self.text = radar_model.load_text_features(self.ckpt_dir)
            self.temp = self.model.temp.detach().float().cpu()
            missing = getattr(self.model, "missing_weights", [])
            note = f" ({len(missing)} weights missing from the checkpoint; see the terminal)" if missing else ""
            self.state, self.detail = "ready", f"RADAR ready on {self.device}{note}"
        except Exception as exc:  # surfaced in the UI instead of killing the server
            self.state, self.detail = "error", f"{type(exc).__name__}: {exc}"
            raise

    def status(self):
        return {
            "state": self.state,
            "detail": self.detail,
            "device": self.device,
            "mock": self.mock,
            "busy": self.busy,
            "activity": self.activity,
            "backend": self.backend,
        }

    def require_ready(self):
        if self.state != "ready":
            raise HTTPException(503, f"RADAR is not ready: {self.detail}")

    def run(self, prep):
        """Organ scores, how each organ was read, segmentation, window count, seconds."""
        progress = lambda text: setattr(self, "activity", text)  # noqa: E731
        if self.mock:
            return mock.run(prep, LABELS, progress)
        feats, how, seg, windows, seconds = self.rm.run(self.model, prep.image, self.device, NEEDED_ORGANS, progress)
        probs = {group: self.rm.score(feats, self.text[group], self.temp) for group in ("radct", "merlin")}
        return probs, how, seg, windows, seconds


# --------------------------------------------------------------------------------------
# Uploaded cases


class Case:
    def __init__(self, workdir):
        self.id = uuid.uuid4().hex[:12]
        self.workdir = workdir
        self.files: list[InputFile] = []
        self.volume = None
        self.series = []
        self.series_uid = None
        self.jpeg = JpegOptions()
        self._prep = None
        self._las_affine = None
        self._display = None
        self.results = None
        self.seg = None  # (z, y, x) uint8 labels in model-input voxels
        self.lock = threading.Lock()
        self.display_lock = threading.Lock()

    def convert(self):
        for name in ("radar_input.nii", "model_input.nii.gz", "segmentation.nii.gz"):
            (self.workdir / name).unlink(missing_ok=True)
        self._prep = self._las_affine = self._display = self.results = self.seg = None
        self.volume, self.series, self.series_uid = build_volume(
            self.files, self.workdir, series_uid=self.series_uid, jpeg=self.jpeg
        )

    def to_json(self):
        return {
            "id": self.id,
            "volume": self.volume.to_json(),
            "series": [s.to_json() for s in self.series],
            "series_uid": self.series_uid,
            "jpeg": self.jpeg.to_json() if self.volume.source == "jpeg" else None,
        }

    def prepared(self, backend):
        """DAMO's preprocessing of this scan (preprocess.Prepared), computed once."""
        with self.lock:
            if self._prep is None:
                path = self.workdir / "radar_input.nii"
                self._las_affine = write_radar_nifti(self.volume.path, path)
                self._prep = preprocess(path, backend)
            return self._prep

    def model_affine(self):
        """Model-input voxel (x, y, z) to world (RAS) mm."""
        return self._las_affine @ self._prep.model_to_las()

    def crop_view(self, backend):
        """The model input in HU for the viewer: (z, y, x) with y anterior to posterior (LPS)."""
        prep = self.prepared(backend)
        hu = np.clip(np.rint(prep.hu()), -32768, 32767).astype(np.int16)
        return np.ascontiguousarray(hu[:, ::-1, :]), prep.spacing_zyx

    def seg_view(self):
        return None if self.seg is None else np.ascontiguousarray(self.seg[:, ::-1, :])

    def display_volume(self):
        """The converted scan for viewing: an LPS-ordered (X, Y, Z) view of volume.nii (read
        from disk on demand), its voxel size in mm and its voxel-to-world affine."""
        with self.display_lock:
            if self._display is None:
                img = nib.load(str(self.volume.path), mmap="r")
                arr = np.asanyarray(img.dataobj)
                start = nib.orientations.io_orientation(img.affine)
                to_lps = nib.orientations.ornt_transform(start, nib.orientations.axcodes2ornt(("L", "P", "S")))
                data = nib.orientations.apply_orientation(arr, to_lps)  # flips and transposes are views
                affine = img.affine @ nib.orientations.inv_ornt_aff(to_lps, arr.shape)
                spacing = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
                self._display = (data, spacing, affine)
            return self._display

    def outline(self):
        """Where the scan data of the model input lies in the original scan, as
        [z0, z1, y0, y1, x0, x1] in image coordinates (voxel i spans i..i+1)."""
        if self._prep is None:
            return None
        dz, dy, dx = (h - l for h, l in zip(self._prep.crop_hi, self._prep.crop_lo))
        box = np.array([[x, y, z, 1.0] for x in (-0.5, dx - 0.5) for y in (-0.5, dy - 0.5) for z in (-0.5, dz - 0.5)])
        corners = (self.model_affine() @ box.T).T[:, :3]
        _, _, affine = self.display_volume()
        vox = (np.linalg.inv(affine) @ np.c_[corners, np.ones(len(corners))].T).T[:, :3] + 0.5
        lo, hi = vox.min(axis=0), vox.max(axis=0)
        return [round(float(v), 2) for v in (lo[2], hi[2], lo[1], hi[1], lo[0], hi[0])]

    def nifti(self, kind, backend):
        """model_input.nii.gz (HU) or segmentation.nii.gz, in the model's voxel grid."""
        prep = self.prepared(backend)
        if kind == "input":
            path = self.workdir / "model_input.nii.gz"
            data = np.clip(np.rint(prep.hu()), -32768, 32767).astype(np.int16)
        else:
            path = self.workdir / "segmentation.nii.gz"
            data = self.seg
        if not path.exists():
            img = nib.Nifti1Image(np.ascontiguousarray(data.transpose(2, 1, 0)), self.model_affine())
            img.header.set_xyzt_units("mm")
            nib.save(img, str(path))
        return path


class CaseStore:
    def __init__(self, root):
        self.root = Path(root)
        self.cases: OrderedDict[str, Case] = OrderedDict()
        self.lock = threading.Lock()

    def new(self):
        case = Case(Path(tempfile.mkdtemp(prefix="case_", dir=self.root)))
        with self.lock:
            self.cases[case.id] = case
            while len(self.cases) > MAX_CASES:
                _, old = self.cases.popitem(last=False)
                shutil.rmtree(old.workdir, ignore_errors=True)
        return case

    def get(self, case_id):
        with self.lock:
            case = self.cases.get(case_id)
            if case is not None:
                self.cases.move_to_end(case_id)
        if case is None or case.volume is None:
            raise HTTPException(404, "Volume not found or expired; please drop the files again.")
        return case

    def drop(self, case_id):
        with self.lock:
            case = self.cases.pop(case_id, None)
        if case is not None:
            shutil.rmtree(case.workdir, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Analysis


def organ_stats(seg, prep):
    """Per label: voxel count, centroid and bounding box (model voxels, z y x), and whether it
    reaches the edge of the scan data (2 voxels, DAMO's margin)."""
    counts = np.bincount(seg.ravel(), minlength=37)[:37]
    per_axis = [
        np.stack([np.bincount(seg[k].ravel(), minlength=37)[:37] for k in range(seg.shape[0])]),
        np.stack([np.bincount(seg[:, k].ravel(), minlength=37)[:37] for k in range(seg.shape[1])]),
        np.stack([np.bincount(seg[:, :, k].ravel(), minlength=37)[:37] for k in range(seg.shape[2])]),
    ]
    dz, dy, dx = (h - l for h, l in zip(prep.crop_hi, prep.crop_lo))
    data = seg[:dz, :dy, :dx]
    faces = [data[:2], data[-2:], data[:, :2], data[:, -2:], data[:, :, :2], data[:, :, -2:]]
    edge = set(int(v) for f in faces for v in np.unique(f))
    stats = {}
    for label in range(1, 37):
        n = int(counts[label])
        if not n:
            continue
        centre, lo, hi = [], [], []
        for hist in per_axis:
            col = hist[:, label]
            idx = np.flatnonzero(col)
            centre.append(float((np.arange(len(col)) * col).sum() / n))
            lo.append(int(idx[0]))
            hi.append(int(idx[-1]) + 1)
        stats[label] = {"voxels": n, "centre": centre, "lo": lo, "hi": hi, "edge": label in edge}
    return stats


def build_results(probs, how, seg, prep, windows, seconds, device, backend):
    voxel_ml = float(np.prod(prep.spacing_zyx)) / 1000.0
    stats = organ_stats(seg, prep)
    ny = seg.shape[1]

    organs = []
    for i, organ in enumerate(LABELS["organs"]):
        s = stats.get(i + 1)
        row = {"key": organ["key"], "label": organ["label"], "id": i + 1, "voxels": 0, "volume_ml": 0.0,
               "how": how.get(organ["key"], "not read" if organ["key"] not in NEEDED_ORGANS else "not found"),
               "edge": False, "centre": None}
        if s:
            # Viewer order: (z, y, x) with y anterior to posterior.
            z, y, x = s["centre"]
            row.update(voxels=s["voxels"], volume_ml=round(s["voxels"] * voxel_ml, 1), edge=s["edge"],
                       centre=[round(z, 1), round(ny - 1 - y, 1), round(x, 1)])
        organs.append(row)

    def rows(group):
        out = []
        for f in LABELS[group]:
            row = {"key": f["key"], "prob": probs[group].get(f["key"])}
            if group == "merlin" and f["key"] == GALLBLADDER_ABSENT:
                n = stats.get(GALLBLADDER_LABEL, {}).get("voxels", 0)
                row.update(prob=None, seg_voxels=n, absent=n < GALLBLADDER_MIN_VOXELS)
            out.append(row)
        return out

    aorta = None
    if stats.get(AORTA_LABEL, {}).get("voxels", 0) >= 200:
        aorta = round(float(prep.hu()[seg == AORTA_LABEL].mean()), 1)

    return {
        "radct": rows("radct"),
        "merlin": rows("merlin"),
        "organs": organs,
        "aorta_hu": aorta,
        "unenhanced": aorta is not None and aorta < UNENHANCED_AORTA_HU,
        "windows": windows,
        "seconds": round(seconds, 1),
        "device": device,
        "preprocessing": backend,
        "mock": False,
    }


def analyze(engine, case):
    prep = case.prepared(engine.backend)
    with engine.lock:
        if case.results is None:
            engine.busy = True
            try:
                probs, how, seg, windows, seconds = engine.run(prep)
                case.seg = seg
                case.results = build_results(probs, how, seg, prep, windows, seconds, engine.device, engine.backend)
                case.results["mock"] = engine.mock
            finally:
                engine.busy = False
                engine.activity = ""
        return case.results


def results_csv(case):
    """The RAD-CT scores in the layout of DAMO's RADAR_infer_results_demo.csv."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["file_name"] + [f"{f['key']} ({f['english']})" for f in LABELS["radct"]])
    probs = {r["key"]: r["prob"] for r in case.results["radct"]}
    name = Path(case.volume.path).name if case.volume.source != "nifti" else case.volume.description
    writer.writerow([name] + ["" if probs[f["key"]] is None else repr(probs[f["key"]]) for f in LABELS["radct"]])
    return "\ufeff" + buf.getvalue()  # utf-8-sig, as DAMO writes it


# --------------------------------------------------------------------------------------
# App


def gz_response(array, dtype, shape_header, extra=None):
    headers = {"Content-Encoding": "gzip", "X-Shape": shape_header, "Cache-Control": "no-store"}
    headers.update(extra or {})
    return Response(gzip.compress(np.ascontiguousarray(array, dtype=dtype).tobytes(), compresslevel=1),
                    media_type="application/octet-stream", headers=headers)


def create_app(engine: Engine, store: CaseStore) -> FastAPI:
    app = FastAPI(title="RADAR reader", docs_url=None, redoc_url=None)

    def safe_prepare(case):
        try:
            return case.prepared(engine.backend)
        except PreprocessError as exc:
            raise HTTPException(422, str(exc))

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        return engine.status()

    @app.get("/api/meta")
    def meta():
        return {
            "labels": LABELS,
            "roi": ROI_SIZE,
            "has_demo": DEMO_CASE.exists(),
            "gallbladder_min_voxels": GALLBLADDER_MIN_VOXELS,
            "unenhanced_aorta_hu": UNENHANCED_AORTA_HU,
        }

    async def finish_case(case):
        try:
            case.files = await run_in_threadpool(expand_zips, case.files, case.workdir)
            await run_in_threadpool(case.convert)
        except ConversionError as exc:
            store.drop(case.id)
            raise HTTPException(422, str(exc))
        except Exception:
            store.drop(case.id)
            raise
        return case.to_json()

    @app.post("/api/cases")
    async def create_case(request: Request):
        form = await request.form(max_files=MAX_UPLOAD_FILES, max_fields=50)
        try:
            uploads = [v for k, v in form.multi_items() if k == "files" and hasattr(v, "read")]
            if not uploads:
                raise HTTPException(400, "No files received.")
            case = store.new()
            raw = case.workdir / "raw"
            raw.mkdir()
            try:
                for i, upload in enumerate(uploads):
                    name = upload.filename or f"file{i}"
                    suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else Path(name).suffix.lower()
                    target = raw / f"{i:06d}{suffix[:12]}"
                    with open(target, "wb") as fh:
                        shutil.copyfileobj(upload.file, fh)
                    case.files.append(InputFile(target, name))
                options = json.loads(form.get("options") or "{}")
                case.jpeg = JpegOptions.from_json(options.get("jpeg"))
            except ConversionError as exc:
                store.drop(case.id)
                raise HTTPException(422, str(exc))
        finally:
            await form.close()
        return await finish_case(case)

    @app.post("/api/demo")
    async def demo_case():
        if not DEMO_CASE.exists():
            raise HTTPException(404, "DAMO's demo case is not in this copy of the repository (data/demo_cases).")
        case = store.new()
        raw = case.workdir / "raw"
        raw.mkdir()
        target = raw / DEMO_CASE.name
        await run_in_threadpool(shutil.copyfile, DEMO_CASE, target)
        case.files = [InputFile(target, DEMO_CASE.name)]
        return await finish_case(case)

    @app.post("/api/cases/{case_id}/convert")
    async def reconvert(case_id: str, request: Request):
        case = store.get(case_id)
        body = await request.json()
        if body.get("series_uid"):
            case.series_uid = body["series_uid"]
        if body.get("jpeg") is not None:
            try:
                case.jpeg = JpegOptions.from_json(body["jpeg"])
            except ConversionError as exc:
                raise HTTPException(422, str(exc))
        try:
            await run_in_threadpool(case.convert)
        except ConversionError as exc:
            raise HTTPException(422, str(exc))
        return case.to_json()

    @app.delete("/api/cases/{case_id}")
    def delete_case(case_id: str):
        store.drop(case_id)
        return {"ok": True}

    @app.get("/api/cases/{case_id}/crop")
    async def crop(case_id: str):
        case = store.get(case_id)
        await run_in_threadpool(safe_prepare, case)
        vol, spacing = await run_in_threadpool(case.crop_view, engine.backend)
        prep = case._prep
        data = [h - l for h, l in zip(prep.crop_hi, prep.crop_lo)]
        return gz_response(vol, "<i2", ",".join(str(n) for n in vol.shape), {
            "X-Spacing": ",".join(f"{s:.4f}" for s in spacing),  # mm, (z, y, x)
            "X-Data": ",".join(str(n) for n in data),  # scan data (not padding) in z, y, x from the start
        })

    @app.get("/api/cases/{case_id}/segmentation")
    def segmentation(case_id: str):
        case = store.get(case_id)
        seg = case.seg_view()
        if seg is None:
            raise HTTPException(404, "Run RADAR on this scan first.")
        return gz_response(seg, "u1", ",".join(str(n) for n in seg.shape))

    @app.get("/api/cases/{case_id}/original")
    def original_info(case_id: str):
        case = store.get(case_id)
        data, spacing, _ = case.display_volume()
        x, y, z = data.shape
        return {
            "shape": [z, y, x],
            "spacing": [round(float(spacing[2]), 4), round(float(spacing[1]), 4), round(float(spacing[0]), 4)],
            "outline": case.outline(),
        }

    @app.get("/api/cases/{case_id}/original/{plane}/{k}")
    def original_slice(case_id: str, plane: str, k: int):
        case = store.get(case_id)
        data, _, _ = case.display_volume()  # LPS (X, Y, Z)
        depth = {"axial": data.shape[2], "coronal": data.shape[1], "sagittal": data.shape[0]}.get(plane)
        if depth is None or not 0 <= k < depth:
            raise HTTPException(404, "No such slice.")
        # Same screen orientation as the model input: rows A->P or S->I, columns R->L or A->P.
        if plane == "axial":
            image = data[:, :, k].T
        elif plane == "coronal":
            image = data[:, k, :].T[::-1]
        else:
            image = data[k, :, :].T[::-1]
        image = np.asarray(image)
        if image.dtype != np.int16:
            image = np.clip(np.rint(image), -32768, 32767)
        return gz_response(image, "<i2", f"{image.shape[0]},{image.shape[1]}")

    @app.get("/api/cases/{case_id}/download/{kind}")
    async def download(case_id: str, kind: str):
        case = store.get(case_id)
        if kind == "volume":
            return FileResponse(case.volume.path, filename="radar_volume" + "".join(case.volume.path.suffixes),
                                media_type="application/octet-stream")
        if kind == "input":
            await run_in_threadpool(safe_prepare, case)
            path = await run_in_threadpool(case.nifti, "input", engine.backend)
            return FileResponse(path, filename="radar_model_input.nii.gz", media_type="application/octet-stream")
        if case.results is None:
            raise HTTPException(404, "Run RADAR on this scan first.")
        if kind == "segmentation":
            path = await run_in_threadpool(case.nifti, "segmentation", engine.backend)
            return FileResponse(path, filename="radar_segmentation.nii.gz", media_type="application/octet-stream")
        if kind == "csv":
            return Response(results_csv(case), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="RADAR_infer_results.csv"'})
        raise HTTPException(404, "Nothing to download.")

    @app.post("/api/cases/{case_id}/analyze")
    async def analyze_case(case_id: str):
        engine.require_ready()
        case = store.get(case_id)
        await run_in_threadpool(safe_prepare, case)
        return await run_in_threadpool(analyze, engine, case)

    return app


# --------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 only on a trusted network")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:1, mps or cpu")
    parser.add_argument("--ckpt-dir", default=str(REPO / "ckpt"), help="Folder with checkpoint_radar_pretrain.pth and the text embeddings")
    parser.add_argument("--mock", action="store_true", help="Skip the weights; made-up organ masks and scores")
    args = parser.parse_args()

    engine = Engine(args.device, args.mock, args.ckpt_dir)
    upload_root = Path(tempfile.mkdtemp(prefix="radar_reader_"))
    atexit.register(shutil.rmtree, upload_root, True)
    store = CaseStore(upload_root)

    threading.Thread(target=engine.load, daemon=True).start()
    print(f"RADAR reader: http://{args.host}:{args.port}{' (mock)' if args.mock else ''}")
    uvicorn.run(create_app(engine, store), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
