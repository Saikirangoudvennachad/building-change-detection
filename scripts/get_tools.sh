#!/usr/bin/env bash
# Download pinned, sha256-checked kind and kubectl binaries into tools/bin/ (gitignored). Nothing system-wide.
#   scripts/get_tools.sh
# Only darwin-arm64 hashes are pinned (the local machine); add others to sha_for to support them.
set -euo pipefail

KIND_VERSION=v0.33.0
KUBECTL_VERSION=v1.37.4
# sha256 published with each release (kind: <asset>.sha256sum on GitHub; kubectl: <binary>.sha256 on dl.k8s.io)
sha_for() {  # works with macOS's bash 3.2 (no associative arrays)
  case "$1" in
    kind-darwin-arm64) echo 0c8c7dbe5e23594a198b786c4bc13dacc101fa6196b0cb0b23a1ca44e61f4b4f ;;
    kubectl-darwin-arm64) echo 8d1fa50cc2f7d4bce004a0fd91c3e4d25cb4f8af4ba72c0ca2f6087c594b4e70 ;;
  esac
}

os=$(uname -s | tr '[:upper:]' '[:lower:]')
arch=$(uname -m); [ "$arch" = x86_64 ] && arch=amd64; [ "$arch" = aarch64 ] && arch=arm64
root=$(cd "$(dirname "$0")/.." && pwd)
bin="$root/tools/bin"
mkdir -p "$bin"

fetch() {  # name url
  local name=$1 url=$2 key="$1-$os-$arch" tmp
  local want; want=$(sha_for "$key")
  [ -n "$want" ] || { echo "no pinned sha256 for $key" >&2; exit 1; }
  if [ -x "$bin/$name" ] && [ "$(shasum -a 256 "$bin/$name" | cut -d' ' -f1)" = "$want" ]; then
    echo "$name: present, sha256 ok"; return
  fi
  tmp=$(mktemp)
  curl -sSfL -o "$tmp" "$url"
  got=$(shasum -a 256 "$tmp" | cut -d' ' -f1)
  if [ "$got" != "$want" ]; then echo "$name: sha256 mismatch ($got)" >&2; rm -f "$tmp"; exit 1; fi
  chmod +x "$tmp" && mv "$tmp" "$bin/$name"
  echo "$name: downloaded, sha256 ok"
}

fetch kind "https://github.com/kubernetes-sigs/kind/releases/download/$KIND_VERSION/kind-$os-$arch"
fetch kubectl "https://dl.k8s.io/release/$KUBECTL_VERSION/bin/$os/$arch/kubectl"
"$bin/kind" version
"$bin/kubectl" version --client
