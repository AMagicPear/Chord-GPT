#!/usr/bin/env bash
# build-paper.sh — render paper-joss.md and paper-ismir.md to PDF.
#
# The papers use Unicode mathematical symbols (∈, ≥) that the default
# LaTeX Computer Modern font does not include. We use xelatex with
# unicode-math and a TeX Gyre math font that ships with TeX Live.
#
# Usage:
#   bash build-paper.sh           # render both papers
#   bash build-paper.sh joss      # render only paper-joss.md
#   bash build-paper.sh ismir     # render only paper-ismir.md
#
# Output: build/paper-joss.pdf and/or build/paper-ismir.pdf
#
# Requirements:
#   - pandoc ≥ 3.0
#   - TeX Live with xelatex, unicode-math, and a TeX Gyre math font
#   - bibliography in paper.bib
#
# Note: JOSS does NOT require a PDF — reviewers read paper.md
# directly. This script is for the author's own preview and for
# any future camera-ready submission that requests PDF output.

set -euo pipefail

cd "$(dirname "$0")"

# Find a TeX Gyre math font that is actually installed.
# We try a list and pick the first one that exists; if none are
# available we fall back to Latin Modern Math (the unicode-math
# default).
MATHFONT=""
for candidate in \
    "TeX Gyre Pagella Math" \
    "TeX Gyre Termes Math" \
    "TeX Gyre Schola Math" \
    "Latin Modern Math" \
    "STIX Two Math"
do
    if fc-list | grep -qi "${candidate% *}" ; then
        MATHFONT="$candidate"
        break
    fi
done

if [ -z "$MATHFONT" ]; then
    echo "WARNING: no TeX Gyre / STIX / Latin Modern math font found."
    echo "Falling back to LaTeX defaults (some Unicode math symbols will"
    echo "be missing in code blocks: ∈, ≥, ≤). The PDF is still produced."
    EXTRA_OPTS=""
else
    echo "Using math font: $MATHFONT"
    HEADER=$(mktemp -t build-paper-XXXXXX.tex)
    trap "rm -f $HEADER" EXIT
    cat > "$HEADER" <<EOF
\usepackage{unicode-math}
\setmathfont{$MATHFONT}
EOF
    EXTRA_OPTS="--include-in-header=$HEADER"
fi

mkdir -p build

render() {
    local src="$1"
    local out="build/${src%.md}.pdf"
    echo "==> Rendering $src -> $out"
    pandoc --cite \
           --bibliography=paper.bib \
           --pdf-engine=xelatex \
           $EXTRA_OPTS \
           "$src" -o "$out"
}

case "${1:-both}" in
    joss)  render paper-joss.md  ;;
    ismir) render paper-ismir.md ;;
    both|*)
        render paper-joss.md
        render paper-ismir.md
        ;;
esac

echo
echo "Done. PDFs in build/."
