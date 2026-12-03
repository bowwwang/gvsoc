# paper_draft

LaTeX drafts of the QuantSparse3D project, IEEE Computer Society journal layout (`IEEEtran`, `compsoc`), after the Overleaf
"IEEE Advanced Demo Template for Computer Science Journals". How to work here: knowledge base note
`notes/general/SKILL_latex-ieee-draft.md`.

| document | what |
|---|---|
| `latency_model.tex` | the back-of-the-envelope model of the per-step latency of sparse attention serving (2026-12-03): per-job latency, channel efficiency, skew, the assumptions, the worked example on the 8x8 |

Build: `make` (latexmk, pdflatex, bibtex; TeX Live 2011 at `/usr/sepp/bin`). Figures in `figures/` are copies of record figures
from `experiments/sparse_attention_framework/`; regenerate them there, then copy. The compiled PDFs are committed next to the
sources so that the draft can be read without building.
