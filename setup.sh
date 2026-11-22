#!/bin/zsh
# Put a patched LILAC checkout next to this repo, with experiments/ copied in.
#   zsh setup.sh            -> ./LILAC
# Then download Loghub-2.0 into LILAC/full_dataset (see README) and add a key file.
set -e
HERE=${0:A:h}
UPSTREAM_COMMIT=163d199f95ddf419044c53681f2b474a9c2d45ce

git clone https://github.com/logpai/LILAC.git "$HERE/LILAC"
cd "$HERE/LILAC"
git checkout -q $UPSTREAM_COMMIT
git apply "$HERE/patches/lilac-cache.patch"
cp -R "$HERE/experiments" ./experiments
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt scipy
echo "Ready: $HERE/LILAC"
