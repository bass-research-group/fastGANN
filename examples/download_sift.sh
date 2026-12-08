#!/usr/bin/env bash
# Download SIFT1M from the TEXMEX corpus into sift/.
set -euo pipefail

if [[ -f sift/sift_base.fvecs ]]; then
    echo "Reusing sift/sift_base.fvecs; skipping SIFT1M download"
    exit 0
fi

wget -nc ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf sift.tar.gz
rm sift.tar.gz
echo "Extracted SIFT1M to sift/"
