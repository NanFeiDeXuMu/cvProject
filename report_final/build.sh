#!/bin/sh
# Local build helper: pdflatex, bibtex, pdflatex x2. Run from the paper folder.
set -e
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log
