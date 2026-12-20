#!/usr/bin/env bash
# End-to-end: env check -> data -> features -> train (GPU) -> evaluate -> pytest -> API + UI -> Playwright -> shutdown.
# Usage: ./run_e2e.sh            (full training, ~6-8 min on an RTX 3090)
#        FAST=1 ./run_e2e.sh     (smaller ensembles/forests for a quick smoke run)
#        PYTHON=python3.12 ./run_e2e.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONPATH="$PWD"
PY="${PYTHON:-python}"
[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a
API_PORT="${API_PORT:-5055}"; UI_PORT="${UI_PORT:-8611}"; API_HOST="${API_HOST:-127.0.0.1}"
mkdir -p outputs/{data,models,feature_viz,plots,metrics,screenshots,logs}
PIDS=()

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
stop_pid() {   # stop only processes this script started (Git Bash: map to Windows pid when needed)
  local pid="$1" w
  kill "$pid" 2>/dev/null || true
  if command -v taskkill >/dev/null 2>&1; then
    w="$(cat "/proc/$pid/winpid" 2>/dev/null || echo "$pid")"; taskkill //F //T //PID "$w" >/dev/null 2>&1 || true
  fi
}
cleanup() { for p in "${PIDS[@]:-}"; do [ -n "$p" ] && stop_pid "$p"; done; }
trap cleanup EXIT INT TERM

step "1/8 Verify Python + CUDA environment"
"$PY" - <<'PYEOF'
import sys, torch, xgboost, econml
print("python", sys.version.split()[0], "| torch", torch.__version__, "| xgboost", xgboost.__version__, "| econml", econml.__version__)
if torch.cuda.is_available():
    print("CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
else:
    print("WARNING: CUDA not available -> every model falls back to CPU (slower, same results)")
PYEOF

step "2/8 Generate synthetic data (50k customers, 20% RCT)"
"$PY" -m src.data.synthetic_generator

step "3/8 Feature engineering + feature plots"
"$PY" -m src.data.feature_engineering

step "4/8 Train + benchmark models (DragonNet CUDA, TARNet, X/DR-Learner, CausalForestDML)"
if [ "${FAST:-0}" = "1" ]; then "$PY" -m src.models.trainer --fast; else "$PY" -m src.models.trainer; fi

step "5/8 Evaluation plots (300 DPI)"
"$PY" -m src.evaluation.visualizer

step "6/8 pytest"
"$PY" -m pytest tests/test_math_and_models.py -q -p no:cacheprovider

step "7/8 Launch Flask API (:$API_PORT) and Streamlit UI (:$UI_PORT)"
"$PY" -m src.api.app > outputs/logs/api.log 2>&1 & PIDS+=($!)
"$PY" -m streamlit run src/ui/streamlit_app.py --server.port "$UI_PORT" --server.headless true \
      --browser.gatherUsageStats false > outputs/logs/streamlit.log 2>&1 & PIDS+=($!)
wait_http() { for _ in $(seq 1 90); do curl -fsS "$1" >/dev/null 2>&1 && return 0; sleep 1; done; echo "timeout waiting for $1"; return 1; }
wait_http "http://$API_HOST:$API_PORT/health"
wait_http "http://127.0.0.1:$UI_PORT/_stcore/health"
echo "API health:"; curl -fsS "http://$API_HOST:$API_PORT/health" | "$PY" -c "import sys,json; d=json.load(sys.stdin); print(' gpu:', d['gpu']['name'], '| model:', d['model']['best_model'], '| llm online:', d['llm']['online'])"

step "8/8 Playwright: verify all 5 Streamlit tabs + screenshots"
"$PY" tests/verify_e2e_playwright.py "http://127.0.0.1:$UI_PORT"

step "Done - artifacts"
ls outputs/metrics outputs/plots outputs/screenshots
echo "Shutting down API and UI..."
