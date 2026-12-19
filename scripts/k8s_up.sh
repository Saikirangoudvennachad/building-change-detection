#!/usr/bin/env bash
# Local Kubernetes: a kind cluster in this project's own Colima profile ("bcd"), the service image loaded
# into it, metrics-server, and the manifests in k8s/. Touches neither the global Docker context nor
# ~/.kube/config: Docker commands use DOCKER_CONTEXT=colima-bcd and kubectl/kind use tools/kubeconfig.
#
#   colima start --profile bcd --cpu 4 --memory 8 --disk 30 --activate=false   # once
#   scripts/get_tools.sh                                                        # kind + kubectl
#   scripts/k8s_up.sh [model dir]      # default exports/siamese_unet/int8_static
#
# Then: source scripts/k8s_env.sh; kubectl -n bcd get pods; curl localhost:30080/readyz
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=k8s_env.sh
source "$root/scripts/k8s_env.sh"
model_dir=$(cd "${1:-$root/exports/siamese_unet/int8_static}" && pwd)
test -f "$model_dir/model.onnx" && test -f "$model_dir/threshold.json"
mkdir -p "$root/logs/k8s"

NODE_IMAGE=kindest/node:v1.37.0@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5
METRICS_SERVER_SHA256=2c8b89d78dadd8e0b73c8d00a684d5e5e067f622616ef0f6af9b0278638cf504

if ! kind get clusters 2>/dev/null | grep -qx bcd; then
  cat > "$root/tools/kind-bcd.yaml" <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: bcd
nodes:
  - role: control-plane
    image: $NODE_IMAGE
    extraMounts:
      - {hostPath: $model_dir, containerPath: /models/bcd, readOnly: true}
      - {hostPath: $root/logs/k8s, containerPath: /var/log/bcd}
    extraPortMappings:
      - {containerPort: 30080, hostPort: 30080, listenAddress: 127.0.0.1}
EOF
  kind create cluster --config "$root/tools/kind-bcd.yaml" --kubeconfig "$KUBECONFIG" --wait 120s
fi

docker build -q -t bcd-service:local "$root"
kind load docker-image bcd-service:local --name bcd

ms="$root/tools/metrics-server-v0.9.2.yaml"
[ -f "$ms" ] || curl -sSfL -o "$ms" \
  https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.9.2/components.yaml
[ "$(shasum -a 256 "$ms" | cut -d' ' -f1)" = "$METRICS_SERVER_SHA256" ] || { echo "metrics-server sha256 mismatch" >&2; exit 1; }
kubectl apply -f "$ms" >/dev/null
# kind's kubelet serves a self-signed certificate: the one extra flag metrics-server needs here
if ! kubectl -n kube-system get deployment metrics-server -o jsonpath='{.spec.template.spec.containers[0].args}' \
    | grep -q kubelet-insecure-tls; then
  kubectl -n kube-system patch deployment metrics-server --type=json \
    -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
fi

kubectl apply -f "$root/k8s/"
# the image tag does not change between local builds: restart so pods pick up the freshly loaded image
kubectl -n bcd rollout restart deployment/bcd-service
kubectl -n bcd rollout status deployment/bcd-service --timeout=180s
kubectl -n kube-system rollout status deployment/metrics-server --timeout=180s
kubectl -n bcd get pods -o wide
