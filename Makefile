PYTHON=python3.11
export PYTHONPATH := $(CURDIR)

.PHONY: data baseline activations train_sae experiments figures paper poster all

data:
	$(PYTHON) experiments/build_eval_set.py

baseline:
	$(PYTHON) experiments/run_baseline.py

activations:
	$(PYTHON) experiments/collect_activations.py

train_sae:
	$(PYTHON) experiments/train_sae.py

experiments:
	$(PYTHON) experiments/run_interventions.py
	$(PYTHON) experiments/run_specificity.py

figures:
	$(PYTHON) experiments/render_figures.py

paper:
	cd paper && /Library/TeX/texbin/pdflatex -interaction=nonstopmode paper.tex && /Library/TeX/texbin/bibtex paper && /Library/TeX/texbin/pdflatex -interaction=nonstopmode paper.tex && /Library/TeX/texbin/pdflatex -interaction=nonstopmode paper.tex

poster:
	cd poster && /Library/TeX/texbin/pdflatex -interaction=nonstopmode poster.tex && /Library/TeX/texbin/pdflatex -interaction=nonstopmode poster.tex

all: data baseline activations train_sae experiments figures paper poster
