#!/usr/bin/env bash
# Build one document (Word, with native equations) from the write-up and its two appendices.
#   scripts/build_writeup.sh [output.docx]
# Needs pandoc (3.x). The result can be imported into Google Docs, which keeps the equations.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/build/zkprobes_writeup.docx}"
mkdir -p "$(dirname "$OUT")"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
{
  # Links between the three files become links inside the single document.
  sed -e 's#(PROTOCOLS_APPENDIX\.md)#(\#appendix-a.-the-protocols)#g' \
      -e 's#(CODE_APPENDIX\.md)#(\#appendix-b.-the-code-and-how-to-run-it)#g' "$ROOT/docs/WRITEUP.md"
  printf '\n\n'
  cat "$ROOT/docs/PROTOCOLS_APPENDIX.md"
  printf '\n\n'
  cat "$ROOT/docs/CODE_APPENDIX.md"
} > "$TMP"
pandoc -f gfm+tex_math_dollars -t docx --metadata title="" "$TMP" -o "$OUT"
echo "wrote $OUT"
