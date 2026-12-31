#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="$ROOT_DIR/web"
ASSETS_DIR="$WEB_DIR/assets"

mkdir -p "$ASSETS_DIR"

echo "==> Building physfx-ffi (wasm32-unknown-unknown, release)..."
(cd "$ROOT_DIR" && cargo build -p physfx-ffi --target wasm32-unknown-unknown --release)

WASM_SRC="$ROOT_DIR/target/wasm32-unknown-unknown/release/physfx_ffi.wasm"
if [[ ! -f "$WASM_SRC" ]]; then
  echo "error: expected WASM artifact at $WASM_SRC" >&2
  exit 1
fi
cp "$WASM_SRC" "$ASSETS_DIR/physfx_ffi.wasm"
echo "==> Copied $WASM_SRC -> $ASSETS_DIR/physfx_ffi.wasm ($(du -h "$ASSETS_DIR/physfx_ffi.wasm" | cut -f1))"

echo "==> Bundling presets/*.physfx.json -> $ASSETS_DIR/presets.json..."
python3 - "$ROOT_DIR/presets" "$ASSETS_DIR/presets.json" <<'PY'
import glob
import json
import os
import sys

presets_dir, out_path = sys.argv[1], sys.argv[2]
items = []

for path in sorted(glob.glob(os.path.join(presets_dir, "*.physfx.json"))):
    stem = os.path.basename(path).replace(".physfx.json", "")
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    meta = doc.get("meta", {})
    events = doc.get("events", [])
    automation = doc.get("automation", [])
    is_continuous = len(events) == 0
    items.append({
        "id": stem,
        "name": meta.get("name", stem),
        "category": meta.get("category", "misc"),
        "description": meta.get("description", ""),
        "continuous": is_continuous,
        "hasAutomation": len(automation) > 0,
        "patch": doc,
    })

with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"presets": items}, f, indent=2)
    f.write("\n")

print(f"==> Bundled {len(items)} presets into {out_path}")
PY

echo "==> Done! Launch locally with:"
echo "    python3 -m http.server -d \"$WEB_DIR\" 8080"
echo "    and open http://localhost:8080"
