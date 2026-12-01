#!/usr/bin/env bash
# Usage: check-self-calls.sh path/to/libpetsc_rs.so
# Fails when the library calls one of its own exported functions through the PLT or the GOT.
# Such a call can bind to the C function in libpetsc instead of the Rust one.
set -euo pipefail
lib=$1
exported=$(nm -D --defined-only "$lib" | awk '$2 == "T" { print $3 }' | sort)
plt=$(readelf -rW "$lib" | awk '/JUMP_SLOT|GLOB_DAT/ { sub(/@.*/, "", $5); print $5 }' | sort -u)
self=$(comm -12 <(echo "$exported") <(echo "$plt"))
if [ -n "$self" ]; then
  echo "$(basename "$lib") calls its own exported functions through the PLT or GOT:" $self
  exit 1
fi
echo "$(basename "$lib"): no PLT or GOT calls to its own exported functions"
