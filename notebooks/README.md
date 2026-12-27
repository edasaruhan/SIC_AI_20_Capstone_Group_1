# Notebooks

The pipeline itself lives in `scripts/` and `src/gapmap/`; notebooks are only for exploration and
figures. Keep reusable code in `src/gapmap/`, call it from the notebook, and clear large outputs
before committing.

`01_eda.ipynb` is the exception: it is committed **with** its charts, so it can be read on GitHub without the data.
Re-run it when the data change (`python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb`);
its last table compares the computed numbers with the documentation.
