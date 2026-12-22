#!/usr/bin/env bash
set -euo pipefail
python3 lego_model.py
pdflatex -interaction=nonstopmode lego_pain_problem.tex
pdflatex -interaction=nonstopmode lego_pain_problem.tex
