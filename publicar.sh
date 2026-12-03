#!/usr/bin/env bash
# Sube Lumen a tu GitHub y lanza la compilación de los instaladores.
# Uso:  bash publicar.sh
set -euo pipefail
cd "$(dirname "$0")"
VERSION="v$(grep -m1 '^version' pyproject.toml | cut -d'"' -f2)"

if ! command -v gh >/dev/null 2>&1; then
  echo "Falta GitHub CLI. Instálalo con:  brew install gh   (Linux: sudo apt install gh)"; exit 1
fi
gh auth status >/dev/null 2>&1 || gh auth login --web --git-protocol https
gh auth setup-git >/dev/null 2>&1 || true
USER_GH="$(gh api user -q .login)"

[ -d .git ] || git init -q -b main
git add -A
git -c user.name="$USER_GH" -c user.email="$USER_GH@users.noreply.github.com" \
  commit -qm "Lumen $VERSION" 2>/dev/null || true

if ! gh repo view "$USER_GH/lumen" >/dev/null 2>&1; then
  gh repo create "$USER_GH/lumen" --public \
    --description "Editor de fotos profesional con máscaras IA — alternativa libre a Lightroom" >/dev/null
fi
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/$USER_GH/lumen.git"
git push -u origin main --force
git tag -f "$VERSION"
git push origin "$VERSION" --force

echo ""
echo "✅ Código subido:        https://github.com/$USER_GH/lumen"
echo "⏳ Instaladores (~15 min): https://github.com/$USER_GH/lumen/releases/tag/$VERSION"
echo "   Progreso:             https://github.com/$USER_GH/lumen/actions"
