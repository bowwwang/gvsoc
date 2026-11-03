# Experiment 5 GVSoC micro-benchmarks. Uses a SEPARATE build/install tree so the installed
# SoftHier model is not touched: make build; make run CASE=p1 [QUEUE=2] [RATE=1.0]
GVSOC_ROOT ?= ../../..
CASE ?= p1
QUEUE ?= 2
RATE ?= 1.0
NB ?= 4000
MODE ?= 0
TARGET = test:case=$(CASE),queue=$(QUEUE),rate=$(RATE),nb_flits=$(NB),mode=$(MODE)
BUILDDIR ?= $(abspath $(GVSOC_ROOT))/build_exp5
INSTALLDIR ?= $(abspath $(GVSOC_ROOT))/install_exp5
WORKDIR ?= $(CURDIR)/build/work/$(CASE)_q$(QUEUE)_r$(RATE)$(if $(filter-out 0,$(MODE)),_m$(MODE))
include $(GVSOC_ROOT)/core/tests/common.mk
