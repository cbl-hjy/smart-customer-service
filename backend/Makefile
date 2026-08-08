# Eval CI + Bad Case Closure 工作流
# AC-10: 暴露 eval-gate / eval-badcase / eval-regression 三个入口
#
# Windows 用户若无 make，可直接用 python 调用：
#   ./venv/Scripts/python.exe scripts/eval_gate.py
#   ./venv/Scripts/python.exe scripts/collect_bad_cases.py
#   ./venv/Scripts/python.exe scripts/regression_check.py

PYTHON := ./venv/Scripts/python.exe

.PHONY: eval-gate eval-badcase eval-regression eval-baseline eval-all

# 评测门禁：读 eval_report.json + 阈值判定 -> eval_gate_result.json
eval-gate:
	$(PYTHON) scripts/eval_gate.py --report data/eval_report.json --result data/eval_gate_result.json

# Bad case 捞取：从 eval_report.json 捞 faithfulness<0.7 -> bad_cases.json
eval-badcase:
	$(PYTHON) scripts/collect_bad_cases.py --report data/eval_report.json --golden data/golden_set.json --output data/bad_cases.json

# 回归对比：当前 eval_report vs 基线 -> markdown 报告
eval-regression:
	$(PYTHON) scripts/regression_check.py --current data/eval_report.json --baseline data/eval_baseline.json

# 保存当前 eval_report 为基线（首次运行或刷新基线时用）
eval-baseline:
	$(PYTHON) -c "import shutil; shutil.copy('data/eval_report.json', 'data/eval_baseline.json'); print('基线已保存 -> data/eval_baseline.json')"

# 一键串行：门禁 -> bad case -> 回归
eval-all: eval-gate eval-badcase eval-regression
	@echo "=== 评测闭环完成 ==="
