"""
Local web annotation tool for histology image artifact segmentation.

Run with:
    pip install flask pillow
    python app.py

Then open http://127.0.0.1:5000 in a browser.
"""

import io
import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_file, render_template, abort
from PIL import Image

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
HIST_DIR = Path("/Users/louisa/PycharmProjects/3Dreconstruction/entire_dataset/histology")
MASK_DIR = Path("/Users/louisa/PycharmProjects/3Dreconstruction/registration/histology_masks")
POLY_DIR = Path("/Users/louisa/PycharmProjects/3Dreconstruction/artifacts-solver/results/polygons")

# Original histology pixel size and the working resolution the polygons live in.
ORIG_UM_PER_PX = 0.93
WORK_UM_PER_PX = 8.0
DOWNSAMPLE_FACTOR = ORIG_UM_PER_PX / WORK_UM_PER_PX  # ~0.116 (orig px -> 8um/px)

# Resolution the canvas image is *displayed* at. Polygons are always stored and
# exported in 8 um/px space (WORK_UM_PER_PX), but we can show a crisper image so
# the annotator sees tissue detail. DISPLAY_UM_PER_PX = ORIG_UM_PER_PX means the
# full original resolution (sharpest, heaviest). The frontend rescales polygons
# to whatever size the image actually comes back as, so this can be tuned freely
# (e.g. 2.0 for a lighter ~2x-downsampled image) without breaking alignment.
DISPLAY_UM_PER_PX = ORIG_UM_PER_PX
DISPLAY_FACTOR = ORIG_UM_PER_PX / DISPLAY_UM_PER_PX  # 1.0 = original resolution

# Port for the local server. NOTE: avoid 5000 on macOS — the AirPlay Receiver
# (Control Center) listens there and returns "403 Forbidden", especially over
# IPv6 (localhost / ::1). Override with the PORT env var if 5001 is taken.
PORT = int(os.environ.get("PORT", "5002"))

# Where session state and exports are written.
EXPORT_DIR = Path(__file__).parent / "exports"
SESSION_STATE_PATH = EXPORT_DIR / "session_state.json"
EXPORT_PATH = EXPORT_DIR / "annotations.json"

# COCO categories.
CATEGORIES = [
    {"id": 1, "name": "fold", "supercategory": "artifact"},
    {"id": 2, "name": "tear", "supercategory": "artifact"},
    {"id": 3, "name": "lumen", "supercategory": "artifact"},
]
CATEGORY_NAME_TO_ID = {c["name"]: c["id"] for c in CATEGORIES}

# Accepted TIFF extensions.
TIFF_EXTENSIONS = (".tiff", ".tif", ".TIFF", ".TIF")

app = Flask(__name__)

# -----------------------------------------------------------------------------
# In-memory session state
# -----------------------------------------------------------------------------
# Keyed by stem name:  { stem: {"polygons": [{"id", "label", "points"}], ...} }
SESSION_STATE = {}


def ensure_export_dir():
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_session_state():
    """Load persisted session state from disk into memory (survives restart)."""
    global SESSION_STATE
    ensure_export_dir()
    if SESSION_STATE_PATH.exists():
        try:
            with open(SESSION_STATE_PATH, "r") as f:
                SESSION_STATE = json.load(f)
            print(f"[init] Loaded session state for {len(SESSION_STATE)} slice(s).")
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[init] WARNING: could not read session state: {exc}")
            SESSION_STATE = {}
    else:
        SESSION_STATE = {}


def persist_session_state():
    """Write the in-memory session state to disk."""
    ensure_export_dir()
    with open(SESSION_STATE_PATH, "w") as f:
        json.dump(SESSION_STATE, f, indent=2)


def tiff_path_for(stem):
    """Return the first existing TIFF path for a stem, or None."""
    for ext in TIFF_EXTENSIONS:
        candidate = HIST_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def polygon_path_for(stem):
    candidate = POLY_DIR / f"{stem}.json"
    return candidate if candidate.exists() else None


def discover_stems():
    """Return a sorted list of stems found by pairing TIFFs with polygon JSONs."""
    tiff_stems = set()
    if HIST_DIR.exists():
        for ext in TIFF_EXTENSIONS:
            for p in HIST_DIR.glob(f"*{ext}"):
                tiff_stems.add(p.stem)

    poly_stems = set()
    if POLY_DIR.exists():
        for p in POLY_DIR.glob("*.json"):
            poly_stems.add(p.stem)

    # Pair TIFFs with polygon JSONs: a stem must have a polygon JSON to be
    # annotatable. We keep stems that have a polygon JSON (the image endpoint
    # gracefully reports a missing image), unioned with any stems we already
    # hold annotations for.
    stems = poly_stems | set(SESSION_STATE.keys())
    # Prefer stems that also have a TIFF first, but still surface the rest.
    return sorted(stems)


def stem_is_annotated(stem):
    """A stem counts as annotated if it has at least one labelled polygon."""
    entry = SESSION_STATE.get(stem)
    if not entry:
        return False
    for poly in entry.get("polygons", []):
        if poly.get("label") in CATEGORY_NAME_TO_ID:
            return True
    return False


def dims_for_stem(stem):
    """Return (width, height) at working resolution for a stem.

    Prefers the polygon JSON's width/height; falls back to opening the TIFF and
    applying the downsample factor.
    """
    poly_path = polygon_path_for(stem)
    if poly_path is not None:
        try:
            with open(poly_path, "r") as f:
                data = json.load(f)
            if "width" in data and "height" in data:
                return int(data["width"]), int(data["height"])
        except (json.JSONDecodeError, OSError, ValueError):
            pass

    tiff_path = tiff_path_for(stem)
    if tiff_path is not None:
        try:
            with Image.open(tiff_path) as im:
                w = max(1, round(im.width * DOWNSAMPLE_FACTOR))
                h = max(1, round(im.height * DOWNSAMPLE_FACTOR))
                return w, h
        except OSError:
            pass

    return 0, 0


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/slices")
def api_slices():
    stems = discover_stems()
    result = [{"stem": s, "annotated": stem_is_annotated(s)} for s in stems]
    return jsonify(result)


@app.route("/api/image/<stem>")
def api_image(stem):
    tiff_path = tiff_path_for(stem)
    if tiff_path is None:
        abort(404, description=f"Image for '{stem}' not found.")

    try:
        with Image.open(tiff_path) as im:
            im = im.convert("RGB")
            # Serve at DISPLAY resolution (full original by default). The frontend
            # rescales polygons (stored at 8 um/px) to the returned image size.
            if abs(DISPLAY_FACTOR - 1.0) > 1e-6:
                new_w = max(1, round(im.width * DISPLAY_FACTOR))
                new_h = max(1, round(im.height * DISPLAY_FACTOR))
                im = im.resize((new_w, new_h), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            buf.seek(0)
    except OSError as exc:
        abort(500, description=f"Could not read image '{stem}': {exc}")

    return send_file(buf, mimetype="image/jpeg")


@app.route("/api/mask/<stem>")
def api_mask(stem):
    mask_path = MASK_DIR / f"{stem}_mask.png"
    if not mask_path.exists():
        abort(404)
    try:
        with Image.open(mask_path) as im:
            im = im.convert("L")
            if abs(DISPLAY_FACTOR - 1.0) > 1e-6:
                new_w = max(1, round(im.width * DISPLAY_FACTOR))
                new_h = max(1, round(im.height * DISPLAY_FACTOR))
                im = im.resize((new_w, new_h), Image.NEAREST)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            buf.seek(0)
    except OSError as exc:
        abort(500, description=f"Could not read mask '{stem}': {exc}")
    return send_file(buf, mimetype="image/png")


@app.route("/api/polygons/<stem>")
def api_polygons(stem):
    # If we already have saved annotations, return those so edits persist.
    if stem in SESSION_STATE:
        entry = SESSION_STATE[stem]
        w, h = dims_for_stem(stem)
        return jsonify({
            "stem": stem,
            "width": entry.get("width", w),
            "height": entry.get("height", h),
            "polygons": entry.get("polygons", []),
        })

    poly_path = polygon_path_for(stem)
    if poly_path is None:
        # No polygon JSON: report empty so the frontend can warn.
        w, h = dims_for_stem(stem)
        return jsonify({"stem": stem, "width": w, "height": h, "polygons": [], "missing": True})

    try:
        with open(poly_path, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        abort(500, description=f"Could not read polygons for '{stem}': {exc}")

    return jsonify(data)


@app.route("/api/save/<stem>", methods=["POST"])
def api_save(stem):
    payload = request.get_json(silent=True)
    if payload is None or "polygons" not in payload:
        abort(400, description="Expected JSON body with a 'polygons' field.")

    w, h = dims_for_stem(stem)
    SESSION_STATE[stem] = {
        "width": w,
        "height": h,
        "polygons": payload["polygons"],
    }
    try:
        persist_session_state()
    except OSError as exc:
        abort(500, description=f"Could not persist session state: {exc}")

    return jsonify({"ok": True, "stem": stem, "annotated": stem_is_annotated(stem)})


def shoelace_area(points):
    """Compute polygon area from a list of [x, y] using the shoelace formula."""
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


@app.route("/api/export", methods=["POST"])
def api_export():
    coco = {
        "info": {
            "description": "Histology artifact segmentation",
            "version": "1.0",
        },
        "images": [],
        "annotations": [],
        "categories": CATEGORIES,
    }

    image_id = 1
    annotation_id = 1
    skipped = 0

    for stem in sorted(SESSION_STATE.keys()):
        entry = SESSION_STATE[stem]
        polygons = entry.get("polygons", [])

        # Determine which polygons are actually labelled.
        labelled = [p for p in polygons if p.get("label") in CATEGORY_NAME_TO_ID]
        if not labelled:
            # Nothing usable on this slice; do not add an image entry.
            for p in polygons:
                if p.get("label") not in CATEGORY_NAME_TO_ID:
                    skipped += 1
                    print(f"[export] WARNING: skipping unlabelled polygon "
                          f"id={p.get('id')} on slice '{stem}'.")
            continue

        width = entry.get("width") or dims_for_stem(stem)[0]
        height = entry.get("height") or dims_for_stem(stem)[1]

        coco["images"].append({
            "id": image_id,
            "file_name": f"{stem}.tiff",
            "width": int(width),
            "height": int(height),
        })

        for p in polygons:
            label = p.get("label")
            if label not in CATEGORY_NAME_TO_ID:
                skipped += 1
                print(f"[export] WARNING: skipping unlabelled polygon "
                      f"id={p.get('id')} on slice '{stem}'.")
                continue

            points = p.get("points", [])
            if len(points) < 3:
                skipped += 1
                print(f"[export] WARNING: skipping degenerate polygon "
                      f"id={p.get('id')} on slice '{stem}' "
                      f"({len(points)} point(s)).")
                continue

            xs = [pt[0] for pt in points]
            ys = [pt[1] for pt in points]
            x_min, y_min = min(xs), min(ys)
            x_max, y_max = max(xs), max(ys)
            bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
            area = shoelace_area(points)

            segmentation = []
            for x, y in points:
                segmentation.extend([x, y])

            coco["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": CATEGORY_NAME_TO_ID[label],
                "bbox": [round(v, 2) for v in bbox],
                "area": round(area, 2),
                "segmentation": [[round(v, 2) for v in segmentation]],
                "iscrowd": 0,
            })
            annotation_id += 1

        image_id += 1

    ensure_export_dir()
    with open(EXPORT_PATH, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"[export] Wrote {len(coco['images'])} image(s), "
          f"{len(coco['annotations'])} annotation(s); skipped {skipped} polygon(s).")

    return send_file(
        EXPORT_PATH,
        mimetype="application/json",
        as_attachment=True,
        download_name="annotations.json",
    )


# -----------------------------------------------------------------------------
# Error handlers (return JSON so the frontend can render messages cleanly)
# -----------------------------------------------------------------------------
@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(500)
def handle_error(err):
    code = getattr(err, "code", 500)
    desc = getattr(err, "description", str(err))
    return jsonify({"error": desc, "code": code}), code


if __name__ == "__main__":
    load_session_state()
    print(f"[init] HIST_DIR = {HIST_DIR.resolve()}")
    print(f"[init] POLY_DIR = {POLY_DIR.resolve()}")
    print(f"[init] downsample factor = {DOWNSAMPLE_FACTOR:.4f}")
    if not HIST_DIR.exists():
        print("[init] WARNING: HIST_DIR does not exist — update the config constant.",
              file=sys.stderr)
    if not POLY_DIR.exists():
        print("[init] WARNING: POLY_DIR does not exist — update the config constant.",
              file=sys.stderr)
    print(f"[init] Open http://127.0.0.1:{PORT} in your browser.")
    app.run(host="127.0.0.1", port=PORT, debug=True)
