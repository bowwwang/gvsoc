# paper_draft

LaTeX drafts of the QuantSparse3D project, IEEE Computer Society journal layout (`IEEEtran`, `compsoc`), after the Overleaf
"IEEE Advanced Demo Template for Computer Science Journals". How to work here: knowledge base note
`notes/general/SKILL_latex-ieee-draft.md`.

| document | what |
|---|---|
| `sparse_attention_serving_3d_softhier.tex` | the paper skeleton "Sparse Attention Serving on 3D SoftHier"; only the latency-model section is written (the back-of-the-envelope discussion of 2026-12-03: per-job latency, channel efficiency, skew, the assumptions, the worked example); the other sections are placeholders |

Written sections: 5 (the latency model, 2026-12-03) and 6.1 (the striping block of the KV cache, 2026-12-07: the selected groups of consecutive tokens, what an access opens in the channel, skew and bandwidth by block, the row hits and misses, the serving efficiency; five double-column figures).

| figure | source |
|---|---|
| `figures/stripe_groups.pdf`, `stripe_layout.pdf`, `stripe_skew_bw.pdf`, `stripe_hits.pdf`, `stripe_efficiency.pdf` | `experiments/common/plot_saf_stripe_paper.py --out experiments/sparse_attention_framework/step9_control/paper` (paper format: 7.1 in wide, 8 pt type, PDF), from the records of the striping study (`step9_control/stage9_*striping*`); copied here by hand |

Build: `make` (explicit pdflatex, bibtex, pdflatex x2 passes; TeX Live 2011 with IEEEtran 1.7a at `/usr/sepp/bin`; no latexmk). Figures, when any, go to `figures/` as copies of record figures
from `experiments/sparse_attention_framework/`; regenerate them there, then copy. The compiled PDFs are committed next to the
sources so that the draft can be read without building.
