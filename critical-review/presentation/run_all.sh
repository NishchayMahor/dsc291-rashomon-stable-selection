#!/bin/sh
# Runs all three experiments in a throwaway uv environment (nothing installed globally).
cd "$(dirname "$0")" && uv run --with scikit-learn --with pandas --with xgboost --with shap \
  sh -c 'python e1_rashomon.py && python e2_rule_vs_shap.py && python e3_simulatability.py && python e4_generality.py && python e5_more.py' > results/run.log 2>&1
echo "done: see results/"
