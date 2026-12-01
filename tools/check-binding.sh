#!/usr/bin/env bash
# Usage: check-binding.sh path/to/libpetsc_rs.so command [args...]
# Runs the command with LD_DEBUG=bindings, then reports for each function that libpetsc_rs exports
# the libraries its calls bound to, over all processes the command started.
# Binding is lazy, so a function that no process called has no binding.
# Fails when the command fails or when a call binds to another library, for example libpetsc.so.
set -uo pipefail
lib=$1
shift
log=$(mktemp -d)
trap 'rm -rf "$log"' EXIT
syms=$(nm -D --defined-only "$lib" | awk '$2 == "T" { print $3 }')
LD_DEBUG=bindings LD_DEBUG_OUTPUT="$log/ld" "$@"
status=$?
cat "$log"/ld.* 2> /dev/null | grep -E "normal symbol \`($(echo $syms | tr ' ' '|'))'" > "$log/bindings"
echo "Bindings of functions exported by $(basename "$lib"):"
for sym in $syms; do
  grep -F "symbol \`$sym'" "$log/bindings" | sed -E 's/.* to ([^ ]+) .*/\1/' | xargs -rn1 basename > "$log/targets" || true
  if [ ! -s "$log/targets" ]; then
    echo "  $sym: not called"
  elif grep -qvxF "$(basename "$lib")" "$log/targets"; then
    echo "  $sym: $(sort "$log/targets" | uniq -c | xargs) <- not only $(basename "$lib")"
    status=1
  else
    echo "  $sym: $(sort "$log/targets" | uniq -c | xargs)"
  fi
done
exit $status
