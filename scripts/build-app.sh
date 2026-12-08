#!/usr/bin/env bash
# Builds app/, QSMbly itself: QSMxT's browser page (its web/dist) and qsmxt.wasm (QSMxT
# for wasm32-wasip1-threads with SIMD, built by QSMxT's web/scripts/build-qsmxt-wasm.sh), both
# from the QSMxT release tag or commit in app/qsmxt-rev. The page runs QSMxT in the browser when served
# statically, as here. The landing page (index.html) links to it; the previous app is at old/.
#
#   scripts/build-app.sh
#
#   QSMXT_SRC=DIR    QSMxT checkout to use (default .qsmxt-src, cloned and moved to the pinned rev)
#   QSMXT_WASM=FILE  an already built qsmxt.wasm for that rev, instead of building it
#
# For a release tag the browser build is downloaded from the release instead
# (qsmxt-<tag>-web-dist.tar.gz and qsmxt-<tag>-wasm32-wasip1-threads.wasm.gz, checked against its
# SHA256SUMS), so no Rust or Node is needed. A release without them, a commit, QSMXT_SRC or
# QSMXT_WASM builds from source: the page with Node (npm), unless the checkout has web/dist in git
# (QSMxT committed it until it moved to building it in CI and releases).
#
# Only app/qsmxt-rev is tracked; the rest of app/ is this script's output, so ./run.sh serves the
# app at /app/ locally as well.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
rev="$(tr -d '[:space:]' < "$here/app/qsmxt-rev")"
src="${QSMXT_SRC:-$here/.qsmxt-src}"

# A QSMxT release tag (vX.Y.Z), or a commit.
tag=""
[[ "$rev" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] && tag="$rev"
# The release's browser build, when it has one: the page (web/dist) and qsmxt.wasm.
from_release() {
  local dl="$here/.qsmxt-release/$tag" base="https://github.com/QSMxT/QSMxT/releases/download/$tag"
  local dist="qsmxt-$tag-web-dist.tar.gz" wasm="qsmxt-$tag-wasm32-wasip1-threads.wasm.gz"
  mkdir -p "$dl"
  curl -fsSL "$base/SHA256SUMS" -o "$dl/SHA256SUMS" || return 1
  grep -q " $dist\$" "$dl/SHA256SUMS" && grep -q " $wasm\$" "$dl/SHA256SUMS" || return 1
  curl -fsSL "$base/$dist" -o "$dl/$dist" && curl -fsSL "$base/$wasm" -o "$dl/$wasm"
  (cd "$dl" && grep -E " ($dist|$wasm)\$" SHA256SUMS | sha256sum -c --quiet -) \
    || { echo "build-app.sh: $tag's browser build does not match its SHA256SUMS" >&2; exit 1; }
  find "$here/app" -mindepth 1 ! -name qsmxt-rev -exec rm -rf {} +
  tar -xzf "$dl/$dist" -C "$here/app"
  mkdir -p "$here/app/qsmxt"
  gunzip -c "$dl/$wasm" > "$here/app/qsmxt/qsmxt.wasm"
}

if [ -n "$tag" ] && [ -z "${QSMXT_SRC:-}" ] && [ -z "${QSMXT_WASM:-}" ] && from_release; then
  echo "app/: QSMxT $tag's browser build, from the release"
else
if [ -z "${QSMXT_SRC:-}" ]; then
  [ -d "$src/.git" ] || git init --quiet "$src"
  if [ -n "$tag" ]; then
    git -C "$src" fetch --quiet --depth 1 --force https://github.com/QSMxT/QSMxT.git "refs/tags/$tag:refs/tags/$tag"
    git -C "$src" checkout --quiet --force --detach "$tag"
  else
    git -C "$src" fetch --quiet --depth 1 https://github.com/QSMxT/QSMxT.git "$rev"
    git -C "$src" checkout --quiet --force --detach FETCH_HEAD
  fi
fi
[ "$(git -C "$src" rev-parse HEAD)" = "$(git -C "$src" rev-parse "$rev^{commit}")" ] \
  || { echo "build-app.sh: $src is not at $rev (app/qsmxt-rev)" >&2; exit 1; }
# A release is stamped with its version, as QSMxT's release workflow stamps its binaries, so the
# app reports QSMxT vX.Y.Z rather than the commit.
if [ -n "$tag" ]; then
  for toml in Cargo.toml crates/qsmxt-engine/Cargo.toml; do
    sed -i "s/^version = .*/version = \"${tag#v}\"/" "$src/$toml"
  done
fi

if [ -z "${QSMXT_WASM:-}" ]; then
  (cd "$src" && { rustup toolchain install >/dev/null 2>&1 || true; } && bash web/scripts/build-qsmxt-wasm.sh)
  QSMXT_WASM="$src/web/public/qsmxt/qsmxt.wasm"
fi

if ! git -C "$src" ls-files --error-unmatch web/dist/index.html >/dev/null 2>&1; then
  rm -rf "$src/web/dist"
  npm --prefix "$src/web" ci && npm --prefix "$src/web" run build
fi

find "$here/app" -mindepth 1 ! -name qsmxt-rev -exec rm -rf {} +
cp -r "$src/web/dist/." "$here/app/"
mkdir -p "$here/app/qsmxt"
cp "$QSMXT_WASM" "$here/app/qsmxt/qsmxt.wasm"
fi

# qsmbly's landing page is the front door (no splash of the page's own; its logo goes back there),
# and a notice says what changed the first time the app opens (js/new-app-notice.js).
grep -q '</head>' "$here/app/index.html"
sed -i 's#</head>#  <meta name="qsmxt-home" content="../">\n  <script src="../js/new-app-notice.js" defer></script>\n</head>#' "$here/app/index.html"
echo "app/ built from QSMxT $rev"
