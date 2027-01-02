#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: $0 [--check] INFRA_REPOSITORY" >&2
  exit 2
}

check=false
if [[ ${1:-} == "--check" ]]; then
  check=true
  shift
fi
[[ $# -eq 1 ]] || usage

deploy_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
infra_root=$(git -C "$1" rev-parse --show-toplevel)

# Active and retained node06 inference Compose projects canonical in ramjet.
# Only the explicit allowlist of non-secret files below is ever mirrored;
# .env files and secrets are never copied.
stacks=(
  qwen38_glm53_kev
  glm53_flash_sm120
  dsv41_flash_node06
  nemochonk_flash_422b
  nemochonk_nano_95b
  qwen4_35b_a3b
  cyber_frost_35b
  zero_cool_mini
)

render_compose() {
  local stack=$1
  local src=$2
  local dst=$3
  local header="# Canonical source: helixml/ramjet/deploy/${stack}/docker-compose.yaml"
  local first_line=""
  IFS= read -r first_line <"$src" || true
  if [[ $first_line == "$header" ]]; then
    cp "$src" "$dst"
  else
    {
      printf '%s\n' "$header"
      cat "$src"
    } >"$dst"
  fi
}

tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

stale=false

for stack in "${stacks[@]}"; do
  src_dir="$deploy_root/$stack"
  target_dir="$infra_root/node06/inference/$stack"

  python3 "$src_dir/validate-compose.py" >/dev/null

  rendered_compose="$tmpdir/${stack}.docker-compose.yaml"
  render_compose "$stack" "$src_dir/docker-compose.yaml" "$rendered_compose"

  files=(
    "docker-compose.yaml:$rendered_compose:0644"
    "validate-compose.py:$src_dir/validate-compose.py:0755"
    "README.md:$src_dir/README.md:0644"
  )

  if $check; then
    for entry in "${files[@]}"; do
      IFS=':' read -r name src_path _mode <<<"$entry"
      target_file="$target_dir/$name"
      if [[ ! -f $target_file ]]; then
        echo "infra mirror is missing: $target_file" >&2
        stale=true
        continue
      fi
      if ! cmp -s "$src_path" "$target_file"; then
        diff -u "$target_file" "$src_path" || true
        stale=true
      fi
    done
  else
    install -d "$target_dir"
    for entry in "${files[@]}"; do
      IFS=':' read -r name src_path mode <<<"$entry"
      install -m "$mode" "$src_path" "$target_dir/$name"
    done
  fi
done

if $check; then
  if $stale; then
    echo "node06 infra mirrors are stale: run $0 $infra_root" >&2
    exit 1
  fi
  echo "node06 infra mirrors are current: $infra_root/node06/inference"
else
  echo "updated node06 infra mirrors: $infra_root/node06/inference"
fi
