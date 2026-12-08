# Minimal CPU PRESTO core used by PISCES; no CUDA or TEMPO executable.
CC ?= gcc
PGPLOT_DIR ?= /usr/lib/pgplot5
PKGS := glib-2.0 cfitsio gsl fftw3f
CPPFLAGS += -I../include -I$(PGPLOT_DIR) $(shell pkg-config --cflags $(PKGS)) -DUSEMMAP -DUSE_FFTW_MALLOC -D_LARGEFILE_SOURCE -D_FILE_OFFSET_BITS=64 -DACCEL_STAGE_GROUPED_CUFFT=1
CFLAGS += -g -Wall -W -fPIC -O3 -ffast-math -fopenmp
LIBS := $(shell pkg-config --libs $(PKGS)) -lerfa -lm -pthread
PLOT_LIBS := -L$(PGPLOT_DIR) -lcpgplot -lpgplot -lX11 -lpng
PRESTOLINK := -L../lib -lpresto $(LIBS) -Wl,--disable-new-dtags,-rpath,'$$ORIGIN/../lib'

PRESTOOBJS = amoeba.o atwood.o barycenter.o birdzap.o cand_output.o\
	characteristics.o cldj.o chkio.o corr_prep.o corr_routines.o\
	correlations.o database.o dcdflib.o dispersion.o\
	fastffts.o fftcalls.o fminbr.o fold.o fresnl.o ioinf.o\
	get_candidates.o iomak.o ipmpar.o maximize_r.o maximize_rz.o\
	maximize_rzw.o median.o minifft.o misc_utils.o clipping.o\
	observatories.o orbint.o output.o read_fft.o readpar.o responses.o\
	rzinterp.o rzwinterp.o select.o sorter.o swapendian.o\
	transpose.o twopass.o twopass_real_fwd.o\
	twopass_real_inv.o vectors.o mask.o\
	fitsfile.o hget.o hput.o imio.o djcl.o range_parse.o
INSTRUMENTOBJS = backend_common.o zerodm.o sigproc_fb.o psrfits.o
PLOT2DOBJS = powerplot.o xyline.o

PROGRAMS := prepfold realfft rednoise zapbirds accelsearch makewisdom
.DEFAULT_GOAL := all
.PHONY: all libpresto $(PROGRAMS) clean
all: libpresto $(PROGRAMS)

libpresto: ../lib/libpresto.so ../lib/pulsars.cat
../lib/libpresto.so: $(PRESTOOBJS) Makefile
	@mkdir -p ../lib
	$(CC) -shared -fopenmp -o $@ $(PRESTOOBJS) $(LIBS)

../lib/pulsars.cat: ../data/pulsars.cat
	@mkdir -p ../lib
	cp $< $@

%.o: %.c $(wildcard ../include/*.h) Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

prepfold: ../bin/prepfold
../bin/prepfold: prepfold.o prepfold_utils.o prepfold_plot.o prepfold_cmd.o polycos.o readpar.o $(PLOT2DOBJS) $(INSTRUMENTOBJS) ../lib/libpresto.so ../lib/pulsars.cat
	@mkdir -p ../bin
	$(CC) -fopenmp -o $@ $(filter %.o,$^) $(PRESTOLINK) $(PLOT_LIBS)

realfft: ../bin/realfft
../bin/realfft: realfft.o realfft_cmd.o ../lib/libpresto.so
	@mkdir -p ../bin
	$(CC) -fopenmp -o $@ $(filter %.o,$^) $(PRESTOLINK)

rednoise: ../bin/rednoise
../bin/rednoise: rednoise.o rednoise_cmd.o ../lib/libpresto.so
	@mkdir -p ../bin
	$(CC) -fopenmp -o $@ $(filter %.o,$^) $(PRESTOLINK)

zapbirds: ../bin/zapbirds
../bin/zapbirds: zapbirds.o zapbirds_cmd.o zapping.o $(PLOT2DOBJS) ../lib/libpresto.so
	@mkdir -p ../bin
	$(CC) -fopenmp -o $@ $(filter %.o,$^) $(PRESTOLINK) $(PLOT_LIBS)

accelsearch: ../bin/accelsearch
../bin/accelsearch: accelsearch.o accelsearch_cmd.o accel_utils.o zapping.o ../lib/libpresto.so
	@mkdir -p ../bin
	$(CC) -fopenmp -o $@ $(filter %.o,$^) $(PRESTOLINK)

makewisdom: ../bin/makewisdom
../bin/makewisdom: makewisdom.o
	@mkdir -p ../bin
	$(CC) -o $@ $< $(LIBS)

clean:
	rm -f *.o ../lib/libpresto.so $(addprefix ../bin/,$(PROGRAMS))
