# Histology Artifact Annotator

A local, single-machine web tool for hand-correcting and labelling polygon
segmentations on histology slices, then exporting them to **COCO JSON** for
training an instance-segmentation model (e.g. RF-DETR).

It loads histology TIFFs and pre-computed polygon JSONs, lets you reshape,
delete, draw, and label polygons in the browser, and exports the labelled set.
There is no database — annotation state lives in memory and is mirrored to a
JSON file on every save, so a server restart never loses work.

---

## How it works at a glance

- **Backend:** Flask (`app.py`). Serves the UI, streams downsampled images,
  serves/saves polygons, and assembles the COCO export.
- **Frontend:** one `templates/index.html` file — vanilla JS + [Fabric.js 5.3.0]
  (from cdnjs, so an internet connection is needed the first time the page
  loads). No build step, no framework.
- **State:** a Python dict keyed by slice stem, persisted to
  `exports/session_state.json` after every save.

### Resolution / coordinate model

All polygon coordinates — in the input JSON, in session state, and in the COCO
export — are in **image-pixel space at 8 µm/px**. Nothing in the UI's
zoom/pan/fit transform ever contaminates the stored coordinates.

| Stage | Resolution | Notes |
|-------|-----------|-------|
| Source TIFF | ~0.93 µm/px | e.g. 5168 × 3448 px |
| **Displayed** image | `DISPLAY_UM_PER_PX` (default = full original res) | served crisp so tissue detail is visible while editing |
| Polygon storage / export | 8 µm/px | e.g. 601 × 401 px |

The image is shown at full resolution while polygons are stored at 8 µm/px. The
frontend computes a `polyScale` (displayed image width ÷ 8 µm/px width, ≈ 8.6)
and scales polygons up to overlay the image; on save/export it divides back out
so stored coordinates are always 8 µm/px. `DISPLAY_UM_PER_PX` in `app.py` tunes
the displayed image resolution (raise it, e.g. to `2.0`, for a lighter image if
full resolution feels heavy) without affecting stored coordinates.

---

## Directory layout

```
annotation_tool/
├── app.py                  # Flask backend
├── templates/
│   └── index.html          # entire frontend (HTML + CSS + JS)
├── histology/              # input: {stem}.tiff  (0.93 µm/px source images)
├── polygons/               # input: {stem}.json  (pre-computed polygons, 8 µm/px)
├── exports/                # created at runtime
│   ├── session_state.json  # autosaved annotation state
│   └── annotations.json    # COCO export
└── README.md
```

`app.py` resolves `HIST_DIR` and `POLY_DIR` to `histology/` and `polygons/`
next to the script:

```python
HIST_DIR = Path(__file__).parent / "histology"
POLY_DIR = Path(__file__).parent / "polygons"
```

Point these at other folders if your data lives elsewhere.

### Expected file naming

- Image: `histology/{stem}.tiff`
- Polygons: `polygons/{stem}.json`

A slice's `{stem}` is the shared prefix (e.g. `BS_5x_00007`). The polygon JSON
has the shape:

```json
{
  "stem": "BS_5x_00007",
  "width": 601,
  "height": 401,
  "resolution_um_per_px": 8.0,
  "polygons": [
    { "id": 0, "points": [[x1, y1], [x2, y2]] }
  ]
}
```

A TIFF without a matching JSON still loads (with zero polygons and a status-bar
warning) so you can annotate from scratch.

---

## Setup

### 1. Dependencies

Python 3.9+ with two packages:

```bash
pip install flask pillow
```

### 2. Get the data

This project's data comes from the Hugging Face dataset
`Louloubib/histology-artifacts-masks`. If you don't already have the
`histology/` and `polygons/` folders populated, download them with a gated
token (the repo's TIFFs go at the root; polygon JSONs live under `polygons/`
named `{stem}_polygons.json` and need the suffix stripped):

```bash
pip install huggingface_hub
```

```python
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download

TOKEN = "hf_..."                      # a token with read access to the repo
REPO  = "Louloubib/histology-artifacts-masks"

api   = HfApi(token=TOKEN)
files = api.list_repo_files(REPO, repo_type="dataset")

hist = Path("histology"); poly = Path("polygons")
hist.mkdir(exist_ok=True); poly.mkdir(exist_ok=True)

def grab(rfile):
    cached = hf_hub_download(REPO, rfile, repo_type="dataset", token=TOKEN)
    if rfile.endswith(".tiff"):
        dst = hist / Path(rfile).name
    else:  # polygons/BS_5x_00007_polygons.json -> polygons/BS_5x_00007.json
        dst = poly / Path(rfile).name.replace("_polygons.json", ".json")
    if not dst.exists():
        shutil.copy(cached, dst)

targets = [f for f in files if f.endswith((".tiff", ".json"))]
with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(grab, targets))
```

> Keep the token out of source control (this repo reads it from `.env.local`
> at the project root: `HF_TOKEN=hf_...`).

### 3. Run

```bash
cd annotation_tool
python app.py
```

Then open <http://127.0.0.1:5001>. The server runs on `127.0.0.1` only
(local use). On startup it prints the resolved `HIST_DIR`/`POLY_DIR`, the
downsample factor, the URL, and warns if either folder is missing.

> **Port note (macOS):** the app uses **port 5001**, not 5000. macOS's AirPlay
> Receiver (Control Center) listens on port 5000 and returns `403 Forbidden`
> — especially via `localhost`/IPv6 — which shadows a Flask app bound there.
> Override the port with `PORT=8000 python app.py` if 5001 is also taken.

---

## The UI

```
┌──────────────────────────────────────────────────────────────────────┐
│  ◀ Prev  Next ▶ | Draw  Delete selected | Fold Tear Lumen | Export …  Slice X/N │  ← toolbar
├───────────┬────────────────────────────────────────────────────────────┤
│ slice list│                                                              │
│ ● BS_..07 │                    histology image                          │
│ ○ BS_..08 │              with crosshatch-filled polygons                 │  ← sidebar + canvas
│ ● BS_..09 │                                                              │
├───────────┴────────────────────────────────────────────────────────────┤
│  Mode: select   Polygons: 12   Zoom: 100%        Saved ✓ / warnings     │  ← status bar
└──────────────────────────────────────────────────────────────────────┘
```

### Sidebar (left, 250 px)

- Scrollable list of every slice (stem name).
- A **green dot** marks slices that already have at least one labelled polygon.
- The currently open slice is highlighted.
- Clicking a slice navigates to it, **auto-saving the current slice first**.

### Toolbar (top)

| Control | Action |
|--------|--------|
| **◀ Previous / Next ▶** | Move between slices (auto-saves current slice first). |
| **Draw** | Toggle draw mode. Highlighted **yellow** when active. |
| **Delete selected** | Remove the selected polygon(s). |
| **Fold / Tear / Lumen** | Assign that label to the selected polygon(s); fill + border colour update immediately. |
| **Export COCO JSON** | Save current slice, then download `annotations.json`. |
| **Slice X / N** | Current position in the slice list. |

### Canvas (centre)

- The histology image is the bottom layer and is **always visible**.
- Polygons are drawn on top with a thin, translucent **diagonal crosshatch
  fill** rather than a solid fill — so the tissue stays legible underneath
  while you adjust boundaries.
- **Holes:** regions with holes are encoded as an exterior ring plus nested
  inner rings (opposite winding). The fill is punched out at the holes so the
  tissue shows through (empty space). Holes are invisible by default; click
  inside one to select it (it gets a dashed outline) and edit its vertices.
- **Zoom:** mouse wheel, centred on the cursor.
- **Pan:** middle-mouse drag, or hold **Space** + left-drag.
- Zoom and pan work at all times, including while drawing.

### Status bar (bottom)

Shows the current **mode** (select / draw), **polygon count** on the slice,
and **zoom %**. A green **`Saved ✓`** flashes for 1.5 s after each save;
yellow warnings (missing polygon JSON) and red errors (image load / network
failures) appear here too.

### Labels & colours

| Label | Crosshatch / border colour | Border width |
|-------|---------------------------|--------------|
| Unlabelled | red `#FF0000` | 1 px |
| Fold | `#FF4444` | 1 px |
| Tear | `#4488FF` | 1 px |
| Lumen | `#FF8C00` | 1 px |
| Selected (any) | keeps its label colour, white border | 2 px |
| Hole | no fill; dashed white outline only when selected | — |

Borders are semi-transparent and the crosshatch is thin/translucent so the
result reads as a soft mask overlay rather than hard vector outlines. Tune the
look via the constants in `makeCrosshatchPattern` (`size`, `sw`, `op`) and the
`width`/alpha in `LABEL_STYLE`.

---

## Working with polygons

### Editing an existing polygon

1. Click it to select — draggable **vertex handles** appear on every vertex.
2. Drag any vertex to reshape; the geometry updates live.
3. With it selected, click **Fold / Tear / Lumen** to label it (and turn the
   sidebar dot green if it's the slice's first label).
4. Press **Delete** / **Backspace**, or use **Delete selected**, to remove it.
5. Click empty canvas to deselect.

### Drawing a new polygon

1. Click **Draw** (button turns yellow). Existing polygons become
   non-interactive.
2. **Left-click** to place each vertex (shown as a small dot with a dashed
   preview line to the cursor).
3. **Double-click** to close the polygon — it's created as *unlabelled*; label
   it afterwards by selecting it and clicking a label button.
4. **Escape** cancels the in-progress drawing.
5. Click **Draw** again to leave draw mode.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| **Cmd/Ctrl + Z** | Undo |
| **Cmd/Ctrl + Shift + Z** (or **Cmd/Ctrl + Y**) | Redo |
| **Space** + left-drag | Pan |
| **Delete** / **Backspace** | Delete selected polygon (select mode) |
| **Escape** | Cancel current drawing (draw mode) / deselect (select mode) |
| **Double-click** | Close polygon (draw mode) |

Undo/redo covers draws, deletes, vertex edits, and label changes (up to 60
steps, reset per slice).

---

## Saving & export

- **Autosave:** the current slice is POSTed to `/api/save/<stem>` before any
  navigation (sidebar click, Prev/Next), and persisted to
  `exports/session_state.json`. Saved points are always converted back to
  8 µm/px image coordinates first.
- **Export:** **Export COCO JSON** saves the current slice, then POSTs to
  `/api/export`, which writes and downloads `exports/annotations.json`.
  - Categories: `fold` (1), `tear` (2), `lumen` (3).
  - Per polygon: `bbox = [x_min, y_min, width, height]`, `area` via the
    shoelace formula, `segmentation` as a flat `[x1, y1, x2, y2, …]` list.
  - **Unlabelled polygons are skipped** and logged to the server console.
  - Exporting with zero annotated slices shows a browser alert and does
    nothing.

---

## HTTP API

| Method & path | Purpose |
|---------------|---------|
| `GET /` | Serve the UI. |
| `GET /api/slices` | List `{stem, annotated}` for all paired slices. |
| `GET /api/image/<stem>` | TIFF → RGB → JPEG at `DISPLAY_UM_PER_PX` (full res by default). |
| `GET /api/polygons/<stem>` | Saved annotations if present, else the source JSON, else empty. |
| `POST /api/save/<stem>` | Store `{polygons:[{id,label,points}]}` and persist to disk. |
| `POST /api/export` | Build, write, and download `annotations.json`. |

Errors are returned as JSON (`{"error": ..., "code": ...}`) so the UI can show
them instead of crashing.

---

## Notes & limits

- **Local tool by design** — it binds to `127.0.0.1` and runs Flask's dev
  server. Don't expose it to a network.
- Slices with a TIFF but no polygon JSON load empty (yellow warning) so you can
  annotate them from scratch.
- The first page load fetches Fabric.js from cdnjs, so it needs internet once.
- Polygons with fewer than 3 points are skipped on export.
