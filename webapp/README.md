# RADAR web UI

A drag-and-drop page for running DAMO Academy's RADAR on your own abdominal CTs. Drop a
scan and the page converts it, shows exactly what RADAR reads, and lists RADAR's scores for
146 findings across 18 organs, the 20 findings of Stanford's Merlin test set, and RADAR's own
segmentation of 36 structures, which you can overlay on the image.

**Research use only.** Model output can be wrong and must be reviewed by a qualified
professional. Do not use it for clinical diagnosis or treatment decisions.

**Non-commercial.** RADAR's code and weights are released under CC BY-NC-SA 4.0. This reader
adapts DAMO's inference code, so it is under the same license (see `LICENSE`). Commercial use,
including a paid reading service, needs a separate agreement with DAMO.

## What you can drop

| Input | How it is handled |
|---|---|
| DICOM folder, files, or `.zip` (any file names, nested folders) | Grouped by series. The largest CT series is picked by default, and you can switch series in the page. Slices are ordered by `ImagePositionPatient`, rescaled to Hounsfield units, and kept in true patient geometry. Localizers in the same series are ignored. Compressed transfer syntaxes (JPEG, JPEG-LS, JPEG 2000) are decoded with pylibjpeg. |
| NIfTI (`.nii`, `.nii.gz`) | Used as is. |
| JPEG/PNG stack of axial slices | Sorted by file name (`slice 2` comes before `slice 10`) and turned into an approximate volume using the export window, display FOV, and slice spacing you enter. |

**RADAR was trained on contrast-enhanced abdominal CT.** The page warns you if the aorta it
segments averages under 100 HU, which suggests an unenhanced scan. JPEGs are a fallback: a
display image keeps only the values inside its export window, so export with a wide window
(WL 0 / WW 2000) and enter the real FOV and slice spacing.

## Run it

The reader lives in a `webapp/` folder inside a clone of DAMO's repository: it imports
RADAR's network from `RADAR_inference/` and reads the weights from `ckpt/`.

```bash
git clone https://github.com/alibaba-damo-academy/damo-radar.git
cd damo-radar                       # put this webapp/ folder here if it is not already
conda create -y -n radar python=3.10
conda activate radar
pip install -r webapp/requirements.txt
cd download_scripts && python download_checkpoints.py --include-patterns checkpoint_radar_pretrain.pth && cd ..
python webapp/server.py
```

Then open <http://127.0.0.1:7863>. (The NV-Reason-CT reader uses 7860, MedGemma 7861 and
Merlin 7862, so all four can run at once.) `webapp/requirements.txt` replaces DAMO's
`requirements.txt` for inference; the reader does not need transformers 4.25 or
bert-base-chinese (see below). The text embeddings RADAR scores against are already in
`ckpt/`, so the checkpoint is the only download. Without `--include-patterns` the script
downloads DAMO's whole model repository, including the BERT files and any other checkpoints.

**Check it against DAMO's own output** once the weights are in place:

```bash
python webapp/check_demo.py
```

This runs the reader's whole pipeline on DAMO's demo case (`data/demo_cases/AC423ccbe.nii.gz`)
and compares the 146 scores with `results/RADAR_infer_results_demo.csv`, which DAMO produced on
an NVIDIA GPU. Scores from different hardware are not bit-identical, so it reports the size of
the differences and ends with MATCH, CLOSE, or DIFFERENT. The page also has a **DAMO demo case**
button that loads the same scan.

| Hardware | Notes |
|---|---|
| Apple Silicon Mac (MPS) | Should work; not yet run on real weights. DAMO ran RADAR on A100 and H20 GPUs. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically, so 3D operations that MPS lacks run on the CPU (slower). The network is a 3D U-Net reading 96 × 256 × 384 windows, which should fit in a few GB. |
| NVIDIA GPU (Linux) | DAMO's own setup. |
| CPU only | Works, but slowly. |

Useful flags:

```bash
python webapp/server.py --device cpu          # pick a device (default: auto = CUDA, then MPS, then CPU)
python webapp/server.py --mock                # no weights: real conversion and preprocessing, made-up masks and scores
python webapp/server.py --ckpt-dir /path/ckpt # weights somewhere else
python webapp/server.py --host 0.0.0.0        # listen on the network (trusted networks only)
```

### One-click start on a Mac

Once the `radar` conda environment exists (above), double-click `webapp/start_mac.command`
in Finder. It starts the server in a Terminal window, opens the page in your default browser
when the server is ready, and stops the server when you close that window. To use a
different Python, set `RADAR_PYTHON`; to use another port, set `RADAR_PORT`.

### Using a remote GPU server

Run the server on the GPU machine, keep it bound to localhost, and tunnel the port:

```bash
ssh -L 7863:127.0.0.1:7863 user@gpu-box   # then on the GPU box: python webapp/server.py
```

## Privacy

- The page loads no third-party scripts, fonts, or analytics. Uploaded files go only to
  the server you started.
- Uploads and converted volumes are kept in a temporary folder. The four most recent
  cases are kept, older ones are deleted, and the folder is removed when the server exits.
  **Clear** deletes a case immediately.
- The converted NIfTI keeps only voxel data and geometry, with no DICOM header fields.
  You are still responsible for de-identification and for handling data under your
  institution's rules.

## What RADAR sees

DAMO's preprocessing (`DataFolder` in `RADAR_inference/inference_demo.py`) runs unchanged:
resample to 1 × 1 × 5 mm (trilinear), clip HU to −300…400 and scale to 0…1, crop to the
bounding box of everything above −300 HU (the body and the table) plus 5 slices and 20 pixels,
and pad at the end of each axis to at least 96 × 256 × 384. RADAR then reads that volume in
overlapping 96 × 256 × 384 windows (48 cm craniocaudal, 25.6 cm AP, 38.4 cm across, overlap
0.25), so unlike Merlin nothing is cropped away. The **Model input** view shows that volume in
HU; **Original** shows the full scan with its extent outlined.

DAMO's code does no reorientation: it was run on the NIfTI files of the Merlin dataset, which
are stored in LAS order (as is its demo case). The reader therefore writes every scan in LAS
order first, with the true voxel sizes, and then runs DAMO's steps. The tests check that every
storage order ends up the same, and `check_demo.py` checks that the reader's model input for
the demo case is identical to DAMO's.

## The results

RADAR segments 36 structures with the U-Net in its vision branch. For each organ that lies
wholly inside a window, it pools that organ's image tokens (three scales) with a learned
organ query and projects them to one feature. Organs never wholly inside a window are read
from a crop centred on them. Each finding's score is the softmax, over "absent" and
"present", of the organ feature against DAMO's precomputed text embeddings, divided by
RADAR's learned temperature.

- **Findings.** DAMO's 146 RAD-CT findings (`ckpt/infer_text_embedding_radar.pt`), grouped by
  organ. DAMO reports a mean AUC of 0.913 over these on about 40,000 real-world exams. The
  scores are not calibrated and DAMO gives no per-finding cut-off; the page flags 50% or more.
  Click a finding to jump to its organ with the overlay on.
- **Merlin set.** The same organ features scored against the embeddings for the 20 findings of
  the Merlin test set (`ckpt/infer_text_embedding_merlin.pt`), as in DAMO's external validation,
  with DAMO's AUC for each (mean 0.883, from `docs/INFERENCE.md`). "Surgically absent
  gallbladder" comes from the segmentation, as in DAMO's script: fewer than 1,000 gallbladder
  voxels counts as absent. Your Merlin reader can score the same scan for comparison.
- **Organs.** Each structure's volume on the model grid, how its feature was obtained (window,
  organ crop, or not found), and whether it reaches the edge of the scan.

Downloads: the scores as a CSV in the layout of DAMO's `RADAR_infer_results_demo.csv`, the
segmentation and the model input as NIfTI (both in world coordinates, so they overlay the
original scan in any viewer), and a one-file HTML summary with images and measurements.

## How the reader differs from DAMO's script

`radar_model.py` keeps DAMO's network, window logic, organ pooling and scoring, and copies
DAMO's helper functions word for word (a test checks this). The differences:

- **No BERT.** DAMO's `RADAR` class also builds a Chinese BERT text encoder, but inference
  only uses precomputed text embeddings. `RadarVision` holds just the modules inference uses,
  under the same names, so the checkpoint loads into it unchanged. Like DAMO's code it loads
  non-strictly; the terminal and the status line report any weight the checkpoint lacks.
- **Any device.** DAMO's code calls `.cuda()` and saved the text embeddings on `cuda:0`; the
  reader picks a device and loads the embeddings with `map_location`.
- **One pass, two finding sets.** Organ features are computed once per scan and scored against
  both embedding files. DAMO's script also computes each organ's feature once (from the first
  window that holds it whole), so the RAD-CT scores are the same as running `inference_demo.py`.
- **No count map.** The stitched segmentation is the argmax of the summed window
  probabilities. DAMO divides by a per-voxel window count first, which is the same for every
  class and does not change the argmax.
- **Missing organs.** If the segmentation finds no voxels of an organ, the reader reports it
  as not found. DAMO's script still calls `center_crop` with the empty mask; the crop then
  depends on how the hardware converts infinity to an integer, so its result is not
  well defined.

## Files

- `server.py`: FastAPI server for uploads, conversion, preprocessing, analysis and downloads.
- `radar_model.py`: RADAR inference adapted from DAMO's `inference_demo.py`.
- `preprocess.py`: the LAS rewrite and DAMO's preprocessing (MONAI, plus a numpy copy for mock mode).
- `convert.py`: DICOM, JPEG/PNG and NIfTI conversion to a HU volume (shared with the other readers).
- `labels.json`: organ and finding names, generated from DAMO's scripts by `make_labels.py`.
- `mock.py`: made-up masks and scores for `--mock`.
- `check_demo.py`: the comparison with DAMO's output for its demo case.
- `static/index.html`: the page (plain HTML/CSS/JS, no build step).
- `test_convert.py`, `test_server.py`: tests that need no weights (`python -m pytest webapp`).
  Without torch and MONAI installed, the check that the numpy and MONAI preprocessing agree is skipped.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | Model state, device, current activity |
| GET | `/api/meta` | Organ and finding labels, whether the demo case is available |
| POST | `/api/cases` | Upload files (multipart `files`, optional `options` JSON); returns the case |
| POST | `/api/demo` | Load DAMO's demo case |
| POST | `/api/cases/{id}/convert` | Rebuild with another DICOM series or JPEG settings |
| GET | `/api/cases/{id}/crop` | Model input in HU, int16, gzip; headers give shape, spacing and the data extent |
| GET | `/api/cases/{id}/original` and `/original/{plane}/{k}` | The full-resolution scan, one slice at a time |
| POST | `/api/cases/{id}/analyze` | Run RADAR; returns scores, organs and timing |
| GET | `/api/cases/{id}/segmentation` | RADAR's label volume on the model-input grid, uint8, gzip |
| GET | `/api/cases/{id}/download/{volume,input,segmentation,csv}` | Files |
| DELETE | `/api/cases/{id}` | Delete a case |

## Credits

RADAR: Zhang et al., "An expert-level generalist AI for abdominal CT diagnosis", *Science*
393, eaec6129 (2026); code and weights at github.com/alibaba-damo-academy/damo-radar and
huggingface.co/radar-generalist (CC BY-NC-SA 4.0). The page and conversion code come from the
author's NV-Reason-CT and Merlin readers.
