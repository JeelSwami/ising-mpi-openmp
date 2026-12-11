MPICC    ?= mpicc
CFLAGS   ?= -O3 -Wall -Wextra -std=c11
OMPFLAGS ?= -fopenmp

ising: ising.c
	$(MPICC) $(CFLAGS) $(OMPFLAGS) ising.c -o ising $(LDLIBS) -lm

test: ising
	python3 check.py

clean:
	rm -f ising

.PHONY: test clean
