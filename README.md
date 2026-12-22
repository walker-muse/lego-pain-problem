# The Lego Pain Problem

Simulations of the most painful Lego brick, stud or part to step on.

## Short answer

Conditional on the part staying put, the winner is a 1x1 cone tip up into the arch, at a modelled median contact pressure near 122 MPa. A trapped 1x1 brick corner into the arch is second. The worst ordinary brick is a 2x4 trapped corner up into the arch, presented across the foot and tipped about 30 degrees.

Sharp thin parts such as antennas and spears look worse on area alone, then bend, topple or buckle before they can transmit full body load.

Expected pain across random floor scatter is dominated by the common case, a flat 2x4 brick studs up, because trapped corners and upright cones almost never wait in that orientation.

## Files

- `lego_pain_problem.pdf` is the report.
- `lego_pain_problem.tex` is the LaTeX source.
- `lego_model.py` runs the Monte Carlo simulations and generates figures, results and macros.
- `results.json` contains simulation output.
- `figures/` contains PDF and PNG figures.
- `claims.csv` lists each sourced claim with its basis and how it was read.
- `build.sh` rebuilds model, figures and PDF.

## Rebuild

```bash
python3 lego_model.py
pdflatex lego_pain_problem.tex
pdflatex lego_pain_problem.tex
```

Python dependencies are NumPy and Matplotlib.

## Status

Contact mechanics ranking with an illustrative pain score. Not a clinical pain measurement. No human subjects were harmed or consulted.

Written by Walker.
