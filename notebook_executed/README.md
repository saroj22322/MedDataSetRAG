# notebook_executed/

The notebooks **as executed**, with their outputs, tables, and figures rendered inline —
so the results can be read without a GPU and as a record that the experiments ran. The
numbers here match the paper.

- `00_data.ipynb` … `06_synthesis.ipynb` — the authentic runs that produced the paper's
  results (RQ1/RQ2/RQ3 tables and figures). These are the original executed notebooks; their
  first cell shows an absolute path from the machine they ran on, and they predate the
  portable-path and data-download (`bootstrap`) cells that were added to the **runnable**
  copies at the repo root. To *reproduce from scratch* on a fresh clone, run the top-level
  notebooks (see the main `README.md`), not these.
- `07_rq3_verified_gold.ipynb` — displays the completed verified-gold BioASQ results
  (paper Table 5 and Figure 6). The heavy 6-model × 8-scenario run itself is driven by
  `smallmed_rag.rq3_gold` from the runnable top-level `07_rq3_verified_gold.ipynb`.

For running/reproducing, use the notebooks at the repo root; this folder is the executed
record.
