#!/usr/bin/env bash
set -uo pipefail

NC='\033[0m' # No Color

printTitle() {
  local blue='\033[1;30;44m'
  local title="Running checks for ${1}"
  printf "${blue}%s${NC}\n" "$title"
}

printSuccess() {
  local green='\033[1;32;42m'
  local txt="Checks for ${1} succeeded!"
  printf "${green}%s${NC}\n" "$txt"
}

printError() {
  local red='\033[1;31;41m'
  local txt="Checks for ${1} failed!"
  printf "${red}%s${NC}\n" "$txt"
}

# Enables the repository's commit-msg hook (see CONTRIBUTING.md), so contributors
# don't need a separate setup step for it.
enableGitHooks() {
  if [ "$(git config --get core.hooksPath 2>/dev/null || true)" != ".githooks" ]; then
    git config core.hooksPath .githooks && echo "Enabled the repository's git hooks (core.hooksPath=.githooks)."
  fi
}

hooks() {
  local project=".githooks"
  printTitle "$project"
  python3 -m unittest discover -s .githooks -v
  if [ $? -ne 0 ]; then
    printError "$project"
    return 1
  fi
  printSuccess "$project"
}

backend() {
  local services=(shared ner nel classify nel_v2 classify_v2)
  # Ensure no outer virtualenv interferes with Poetry's per-module environments.
  unset VIRTUAL_ENV

  for service in "${services[@]}"; do
    local project="backend/${service}"
    local install_args=(--no-interaction)
    if [ "$service" = "shared" ]; then
      install_args+=(--no-root)
    elif [ "$service" = "nel_v2" ]; then
      install_args+=(--extras inference)
    fi
    printTitle "$project"
    (
      cd "$project" || exit 1
      poetry install "${install_args[@]}" && poetry run pytest
    )
    if [ $? -ne 0 ]; then
      printError "$project"
      return 1
    fi
    printSuccess "$project"
  done
}

frontend() {
  local apps=(app docs)
  for app_dir in "${apps[@]}"; do
    printTitle "$app_dir"
    (
      cd "$app_dir" || exit 1
      yarn install --frozen-lockfile && \
      VITE_FIREBASE_API_KEY=ci-placeholder \
      VITE_FIREBASE_AUTH_DOMAIN=ci-placeholder \
      VITE_FIREBASE_PROJECT_ID=ci-placeholder \
      VITE_API_BASE_URL=ci-placeholder \
      VITE_DOCS_URL=ci-placeholder \
      yarn build
    )
    if [ $? -ne 0 ]; then
      printError "$app_dir"
      return 1
    fi
    printSuccess "$app_dir"
  done
}

run_all() {
  hooks && backend && frontend
}

cd "$(dirname "$0")" || exit 1
enableGitHooks

case "${1:-}" in
  --all)
    run_all
    exit $?
    ;;
  --backend)
    backend
    exit $?
    ;;
  --frontend)
    frontend
    exit $?
    ;;
  --hooks)
    hooks
    exit $?
    ;;
  --help|-h)
    echo "Usage: $0 [--all | --backend | --frontend | --hooks]"
    exit 0
    ;;
  "")
    ;;
  *)
    echo "Unknown option: $1" >&2
    echo "Usage: $0 [--all | --backend | --frontend | --hooks]" >&2
    exit 2
    ;;
esac

PS3="Select what you want to build and test: "
OPTIONS="All Backend Frontend Hooks"
select opt in $OPTIONS; do
  case "$REPLY" in
    1)
      run_all
      exit $?
      ;;
    2)
      backend
      exit $?
      ;;
    3)
      frontend
      exit $?
      ;;
    4)
      hooks
      exit $?
      ;;
    *)
      echo "Invalid option"
      ;;
  esac
done
