#!/usr/bin/env bash
# =============================================================================
# push_to_github.sh — 一键将本项目【源码】提交并推送至 GitHub
# =============================================================================
# 原则：只提交源码 + 部署配置 + 公开 README；日志、数据、.env、密钥、
#       内部文档一律不提交（由 .gitignore 拦截，脚本再做第二道安全自检）。
#
# 用法（在项目根目录执行）：
#   ./scripts/push_to_github.sh https://github.com/<你的用户名>/<仓库名>.git
#   ./scripts/push_to_github.sh git@github.com:<用户名>/<仓库名>.git main
#   ./scripts/push_to_github.sh                        # remote 已配置时直接用
#   ./scripts/push_to_github.sh -m "自定义提交说明" URL  # 自定义 commit message
#
# 常用选项：
#   --dry-run  只做安全检查与文件预览，不提交、不推送（推荐先跑一遍）
#   --yes      跳过确认，直接执行
#
# 前置条件：已在 GitHub 上创建好空仓库（不要勾选任何初始化文件）。
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."          # 无论从哪调用，都回到项目根目录
ROOT="$(pwd)"

# ── 参数解析 ─────────────────────────────────────────────────────────────────
REPO_URL=""
BRANCH="main"
COMMIT_MSG="Initial commit: RAG-based smart customer service (FastAPI + React)"
DRY_RUN=0
AUTO_YES=0

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --yes)     AUTO_YES=1; shift ;;
    -m)        COMMIT_MSG="$2"; shift 2 ;;
    -b)        BRANCH="$2"; shift 2 ;;
    http*|git@*) REPO_URL="$1"; shift ;;
    *)         BRANCH="$1"; shift ;;   # 裸参数视为分支名
  esac
done

# ── 颜色输出（Windows Git Bash 兼容）────────────────────────────────────────
if [ -t 1 ]; then
  C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'; C_RED=$'\033[31m'; C_BOLD=$'\033[1m'; C_OFF=$'\033[0m'
else
  C_GREEN=""; C_YELLOW=""; C_RED=""; C_BOLD=""; C_OFF=""
fi
ok()   { echo "${C_GREEN}✓${C_OFF} $*"; }
warn() { echo "${C_YELLOW}!${C_OFF} $*"; }
fail() { echo "${C_RED}✗ $*${C_OFF}"; }

# ── 0. 前置检查 ──────────────────────────────────────────────────────────────
echo "${C_BOLD}==> 检查 git 环境${C_OFF}"
command -v git >/dev/null || { fail "未找到 git，请先安装并配置 Git Bash / Git for Windows"; exit 1; }
if [ -z "$(git config user.name)" ] || [ -z "$(git config user.email)" ]; then
  warn "尚未配置 git 身份，正在使用占位身份（建议之后改回自己的）"
  git config user.name  "smart-customer-service"
  git config user.email "dev@smart-customer-service.local"
fi

# ── 1. 清空暂存区，按最新 .gitignore 重新收集 ───────────────────────────────
echo "${C_BOLD}==> 清理旧暂存区并按 .gitignore 重新收集文件${C_OFF}"
# 首次提交（无 commit）时 git reset 会失败，改用 git rm --cached 清空 index
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  git reset -q
else
  git rm -r --cached . -q >/dev/null 2>&1 || true
fi
git add -A
TOTAL=$(git diff --cached --name-only | wc -l | tr -d ' ')
ok "已暂存 $TOTAL 个文件"

# ── 2. 安全自检（第二道防线，防止敏感文件漏网）─────────────────────────────
echo "${C_BOLD}==> 安全自检：扫描 .env / 密钥 / 日志 / 数据库 / 数据 / 内部文档${C_OFF}"
BAD=$(git diff --cached --name-only | grep -E \
  -e '(^|/)(\.env(dev|prod|local|test|$)|\.env\.local)$' \
  -e '\.(key|pem|p12|jks|cer|crt|db|sqlite3?|db-wal|db-shm|log|sse|err|pyc|tmp)$' \
  -e '(^|/)(node_modules|venv|__pycache__|dist|docs|\.phoenix|\.workbuddy|\.claude)/' \
  -e '(^|/)(CLAUDE|CONTEXT|PROJECT_CONTEXT)\.md$' \
  -e '_REPORT_[0-9]' \
  -e 'backend/data/raw/.*\.md$' \
  -e '(^|/)backend/backend\.py$' \
  -e '(^|/)backend/run_phoenix\.py$' \
  -e '(^|/)backend/verify_[^/]*\.py$' \
  -e '(^|/)loadtest_' \
  || true)

if [ -n "$BAD" ]; then
  echo
  fail "检测到以下文件不应提交，已中止（请补充 .gitignore 后重试）："
  echo "$BAD" | sed 's/^/    /'
  echo
  echo "提示：如确认某条规则过严，可编辑 .gitignore 放宽，再重新运行本脚本。"
  exit 1
fi
ok "未发现敏感文件"

# ── 3. 预览待提交内容 ───────────────────────────────────────────────────────
echo "${C_BOLD}==> 待提交文件预览（共 $TOTAL 个）${C_OFF}"
git diff --cached --name-only | awk -F/ '{ if (NF==1) print "root: "$0; else print $1"/"$2 }' | sort | uniq -c | sort -rn | head -20
echo

# 文件数量过少时给出告警
if [ "$TOTAL" -lt 20 ]; then
  warn "暂存文件数偏少（$TOTAL），请确认源码路径是否正确"
fi

# ── 4. 确认 ──────────────────────────────────────────────────────────────────
if [ "$DRY_RUN" = "1" ]; then
  echo "${C_YELLOW}--dry-run 模式：检查完毕，未执行提交/推送。${C_OFF}"
  echo "确认无误后运行（去掉 --dry-run）："
  echo "    ./scripts/push_to_github.sh $REPO_URL $BRANCH"
  exit 0
fi

if [ "$AUTO_YES" != "1" ]; then
  read -r -p "确认提交以上文件并推送？[y/N] " ans
  case "$ans" in
    y|Y|yes|YES) ;;
    *) echo "已取消。"; exit 0 ;;
  esac
fi

# ── 5. 提交 ──────────────────────────────────────────────────────────────────
echo "${C_BOLD}==> 创建 commit${C_OFF}"
git add -A   # 确认后再 add 一次，保证 index 最新
git commit -q -m "$COMMIT_MSG"
ok "commit 完成：$(git log -1 --format='%h %s')"

# ── 6. 关联 remote 并推送 ────────────────────────────────────────────────────
if [ -n "$REPO_URL" ]; then
  if git remote | grep -qx origin; then
    git remote set-url origin "$REPO_URL"
    warn "已更新已有 origin 地址"
  else
    git remote add origin "$REPO_URL"
  fi
  ok "remote origin = $REPO_URL"
elif ! git remote | grep -qx origin; then
  fail "未指定仓库地址且不存在 origin，无法推送。用法："
  echo "    ./scripts/push_to_github.sh https://github.com/<用户名>/<仓库名>.git"
  exit 1
fi

CUR_BRANCH=$(git branch --show-current)
if [ "$CUR_BRANCH" != "$BRANCH" ]; then
  git branch -M "$BRANCH"   # 如当前是 master，重命名为 main
  ok "分支已重命名为 $BRANCH"
fi

echo "${C_BOLD}==> 推送至 GitHub${C_OFF}"
git push -u origin "$BRANCH"

echo
ok "${C_BOLD}全部完成！${C_OFF}"
echo "    仓库地址: $(git remote get-url origin)"
echo "    分支:     $BRANCH"
echo "    提交:     $(git log -1 --format='%h %s')"
echo
echo "后续改动只需重复运行：./scripts/push_to_github.sh"
echo "（未提供 URL 时使用已配置的 origin，自动 add -> 自检 -> 提交 -> 推送）"
