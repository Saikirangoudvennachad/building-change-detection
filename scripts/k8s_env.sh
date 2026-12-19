# Source this for the project's tools, Docker context and kubeconfig (no global changes):
#   source scripts/k8s_env.sh
_bcd_root=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)
export PATH="$_bcd_root/tools/bin:$PATH"
export DOCKER_CONTEXT=colima-bcd
export KUBECONFIG="$_bcd_root/tools/kubeconfig"
