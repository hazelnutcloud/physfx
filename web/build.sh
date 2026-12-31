#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="$ROOT_DIR/web"
ASSETS_DIR="$WEB_DIR/assets"
FIREARMS_DIR="$WEB_DIR/firearms"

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

# Validate declarative firearm patch templates when `physfx` CLI binary is available.
PHYSFX_BIN=""
if [[ -x "$ROOT_DIR/target/release/physfx" ]]; then
  PHYSFX_BIN="$ROOT_DIR/target/release/physfx"
elif [[ -x "$ROOT_DIR/target/debug/physfx" ]]; then
  PHYSFX_BIN="$ROOT_DIR/target/debug/physfx"
elif command -v physfx >/dev/null 2>&1; then
  PHYSFX_BIN="$(command -v physfx)"
fi

if [[ -n "$PHYSFX_BIN" ]]; then
  echo "==> Validating all firearm patch templates with $PHYSFX_BIN..."
  shopt -s nullglob
  templates=("$FIREARMS_DIR"/*/patch-template.json)
  shopt -u nullglob
  if [[ ${#templates[@]} -eq 0 ]]; then
    echo "warning: no firearm patch-template.json files found under $FIREARMS_DIR" >&2
  else
    validated=0
    for tpl in "${templates[@]}"; do
      echo "    validating ${tpl#"$ROOT_DIR/"}"
      "$PHYSFX_BIN" validate "$tpl"
      validated=$((validated + 1))
    done
    echo "==> Validated $validated firearm patch template(s)."
  fi
else
  echo "==> Note: 'physfx' CLI binary not found (build with 'cargo build -p physfx-cli --release' to enable template validation)."
fi

if command -v node >/dev/null 2>&1; then
  echo "==> Syntax-checking web/js/*.js with node --check..."
  for jsfile in "$WEB_DIR"/js/*.js; do
    node --check "$jsfile"
  done
  echo "==> All web/js/*.js passed node --check."
fi

echo "==> Done! Launch locally with:"
echo "    python3 -m http.server -d \"$WEB_DIR\" 8080"
echo "    and open http://localhost:8080"
