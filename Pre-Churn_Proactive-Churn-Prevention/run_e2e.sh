#!/usr/bin/env bash
# One-command lifecycle: env check -> data/features/train/eval -> pytest -> API + Streamlit + Playwright -> README update.
# Usage: bash run_e2e.sh [--quick]        (env: PYTHON=python  API_PORT=5000  UI_PORT=8501)
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PYTHON:-python}"
API_PORT="${API_PORT:-5000}"; UI_PORT="${UI_PORT:-8501}"
QUICK=""; [[ "${1:-}" == "--quick" ]] && QUICK="--quick"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PIDS=()

cleanup() {
  local rc=$?
  for pid in "${PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null && wait "$pid" 2>/dev/null || true
  done
  [[ $rc -ne 0 ]] && echo "!! run_e2e.sh failed (exit $rc) - see outputs/logs/" >&2
  exit $rc
}
trap cleanup EXIT INT TERM

step() { echo; echo "==> $*"; }
wait_http() {  # url, timeout_s
  for ((i = 0; i < $2; i++)); do
    "$PY" - "$1" <<'PYEOF' && return 0 || sleep 1
import sys, urllib.request
try:
    urllib.request.urlopen(sys.argv[1], timeout=2); sys.exit(0)
except Exception:
    sys.exit(1)
PYEOF
  done
  echo "timeout waiting for $1" >&2; return 1
}

step "1/4 Environment check"
"$PY" --version
"$PY" - <<'PYEOF'
import importlib.util, sys
mods = ["torch", "xgboost", "lifelines", "sksurv", "flask", "flasgger", "streamlit", "plotly", "pydantic", "playwright", "pytest"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing packages: {missing} -> pip install -r requirements.txt")
import torch
if torch.cuda.is_available():
    print(f"CUDA OK: {torch.cuda.get_device_name(0)} (torch CUDA {torch.version.cuda})")
else:
    print("WARNING: CUDA unavailable - GPU models fall back to CPU")
PYEOF
mkdir -p outputs/{data,models,plots,feature_visualizations,metrics,screenshots,logs}

step "2/4 Train & evaluate pipeline ${QUICK}"
"$PY" -m src.pipeline.train_and_evaluate $QUICK

step "3/4 Unit & integration tests"
"$PY" -m pytest tests/test_survival_pipeline.py -v

step "4/4 Live API + Streamlit + Playwright verification"
"$PY" -m api.app > outputs/logs/api_server.log 2>&1 & PIDS+=($!)
"$PY" -m streamlit run app/streamlit_app.py --server.port "$UI_PORT" --server.address 127.0.0.1 --server.headless true \
      --browser.gatherUsageStats false > outputs/logs/streamlit_server.log 2>&1 & PIDS+=($!)
wait_http "http://127.0.0.1:${API_PORT}/health" 90
wait_http "http://127.0.0.1:${UI_PORT}/_stcore/health" 90
"$PY" tests/verify_ui_playwright.py --api "http://127.0.0.1:${API_PORT}" --ui "http://127.0.0.1:${UI_PORT}"

step "Updating README benchmark section"
"$PY" -m src.pipeline.update_readme
echo; echo "E2E COMPLETE - artifacts in outputs/ (screenshots in outputs/screenshots/)"
