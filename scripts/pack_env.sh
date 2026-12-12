#!/bin/bash
# Pack the `multiagent` conda env into one tarball so that compute
# jobs can stage it to node-local disk (scripts/stage_env.sh).
#
# Why: the env is ~94k small files. Importing it from NFS on a cold compute node
# took hours (torch alone 11 min). One sequential read of a
# tarball takes a minute or two. The env relocates as a plain tarball: its
# shared libraries use $ORIGIN-relative RPATHs, and jobs run everything as
# `<local>/bin/python -m ...`, never through the shebangs in bin/.
#
#   scripts/pack_env.sh        # idempotent: re-run after any pip install in the env
#
# Output: $ENV_TAR_DIR/multiagent-<date>-<hash>.tar.zst and the symlink
# multiagent-latest.tar.zst. The hash is of `pip list --format=freeze`.
# Paths come from scripts/cluster.env (copy scripts/cluster.env.example).
set -euo pipefail

cd "$(dirname "$0")/.."
[ -f scripts/cluster.env ] || { echo "scripts/cluster.env is missing; copy scripts/cluster.env.example and edit it"; exit 1; }
source scripts/cluster.env

E=${ENV_PREFIX:-$CONDA_BASE/envs/multiagent}
OUT_DIR=${OUT_DIR:-$ENV_TAR_DIR}
ZSTD=$(command -v zstd || echo "$CONDA_BASE/bin/zstd")
mkdir -p "$OUT_DIR"

HASH=$("$E/bin/python" -m pip list --format=freeze 2>/dev/null | sha1sum | cut -c1-8)
OUT="$OUT_DIR/multiagent-$(date +%Y%m%d)-$HASH.tar.zst"
if [ -s "$OUT" ]; then
    echo "up to date: $OUT"
else
    echo "$(date)  packing $E -> $OUT"
    tar -C "$E" -I "$ZSTD -3 -T0" -cf "$OUT.partial" . && mv "$OUT.partial" "$OUT"
fi
ln -sfn "$(basename "$OUT")" "$OUT_DIR/multiagent-latest.tar.zst"
ls -lh "$OUT" "$OUT_DIR/multiagent-latest.tar.zst"
echo "$(date)  done"
