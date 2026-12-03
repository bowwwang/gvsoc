# Paper drafts of the QuantSparse3D project. One target per document; explicit pdflatex / bibtex passes (the latexmk of
# /usr/sepp/bin fails on a Perl module version). TeX Live 2011 with IEEEtran V1.7a.
#   make            builds every draft
#   make clean      removes the auxiliary files (keeps the PDFs)
DOCS = sparse_attention_serving_3d_softhier
PDFS = $(DOCS:%=%.pdf)

all: $(PDFS)

%.pdf: %.tex references.bib $(wildcard figures/*)
	pdflatex -interaction=nonstopmode -halt-on-error $< | tail -3
	bibtex $(basename $<)
	pdflatex -interaction=nonstopmode -halt-on-error $< | tail -1
	pdflatex -interaction=nonstopmode -halt-on-error $< | tail -3

clean:
	rm -f $(DOCS:%=%.aux) $(DOCS:%=%.log) $(DOCS:%=%.bbl) $(DOCS:%=%.blg) $(DOCS:%=%.out) $(DOCS:%=%.toc)

.PHONY: all clean
