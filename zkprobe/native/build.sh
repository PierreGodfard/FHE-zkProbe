#!/bin/sh
# Build libgl.so next to this script.
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fopenmp -shared -fPIC -o libgl.so gl.c
echo "built $(pwd)/libgl.so"
