# Builds libtso_kernels.so for the GPU of this machine (needs nvcc). Use ARCH=sm_XX to target another one.
NVCC ?= nvcc
ARCH ?= native
FLAGS = -O3 -use_fast_math -Xcompiler -fPIC -arch=$(ARCH)
OBJ = window_attention.o selective_scan.o block.o token_matmul.o

libtso_kernels.so: $(OBJ)
	$(NVCC) -shared -cudart shared -arch=$(ARCH) $^ -o $@

# 200 registers let three blocks run at once on each SM
selective_scan.o: FLAGS += -maxrregcount=200

%.o: %.cu common.cuh
	$(NVCC) $(FLAGS) -c $< -o $@

clean:
	rm -f *.o *.so
.PHONY: clean
