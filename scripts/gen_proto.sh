#!/usr/bin/env bash
# Generate Python gRPC stubs from proto/.
# Output lands inside the installed package so imports work via
# `from sentinelrag.grpc_server._generated import rag_pb2, rag_pb2_grpc`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/src/sentinelrag/grpc_server/_generated"

mkdir -p "${OUT}"
touch "${OUT}/__init__.py"

python -m grpc_tools.protoc \
  -I"${ROOT}/proto" \
  --python_out="${OUT}" \
  --grpc_python_out="${OUT}" \
  "${ROOT}/proto/sentinelrag/v1/rag.proto"

# protoc emits files under OUT/sentinelrag/v1/. Flatten to OUT/.
if [ -d "${OUT}/sentinelrag/v1" ]; then
  mv "${OUT}"/sentinelrag/v1/*.py "${OUT}/"
  rm -rf "${OUT}/sentinelrag"
fi

# rag_pb2_grpc.py imports rag_pb2 via the proto package path. Rewrite
# it to a package-relative import so we don't need to install a second
# namespace package at runtime.
if [ -f "${OUT}/rag_pb2_grpc.py" ]; then
  sed -i.bak \
    -e 's/from sentinelrag.v1 import rag_pb2 as sentinelrag_dot_v1_dot_rag__pb2/from . import rag_pb2 as sentinelrag_dot_v1_dot_rag__pb2/' \
    "${OUT}/rag_pb2_grpc.py"
  rm -f "${OUT}/rag_pb2_grpc.py.bak"
fi

echo "proto stubs generated in ${OUT}"
