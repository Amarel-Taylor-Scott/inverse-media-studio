#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="${1:-inverse-media-studio}"
REPO_DESC="Closed-loop iterative inverse recreation studio: Video-to-Three.js scenes, articulated performers, and PyTorch DDSP music/MIDI synthesis + zero-CDN WebGL2 studio"

cd "$(dirname "$0")"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git init -b main
fi

git add -A
if ! git diff --cached --quiet; then
  git commit -m "Publish Inverse Media Studio: iterative video-to-3D, performer, and PyTorch DDSP music loops"
fi

OWNER="$(gh api user --jq .login)"
if ! gh repo view "${OWNER}/${REPO_NAME}" >/dev/null 2>&1; then
  gh repo create "${REPO_NAME}" --public --description "${REPO_DESC}" --source=. --remote=origin --push
else
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/${OWNER}/${REPO_NAME}.git"
  git push -u origin main
fi

gh api --method POST "repos/${OWNER}/${REPO_NAME}/pages" \
  -f source[branch]=main \
  -f source[path]=/ >/dev/null 2>&1 || true

echo "Published: https://github.com/${OWNER}/${REPO_NAME}"
echo "Live Studio: https://${OWNER,,}.github.io/${REPO_NAME}/"
