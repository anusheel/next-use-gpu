# Native 5-layer GPU ablation builds for use-gpu (Metal 4, NVIDIA CUDA, Vulkan Compute)
CXX ?= c++
NVCC ?= nvcc
GLSLC ?= glslc

.PHONY: metal cuda cuda-gds vulkan clean

metal:
	clang++ -O3 -std=c++17 -fobjc-arc -framework Foundation -framework Metal apple_silicon_v2.mm -o apple_silicon_v2

cuda:
	$(NVCC) -O3 -arch=native -std=c++17 cuda_v2.cu -o cuda_v2

cuda-gds:
	$(NVCC) -O3 -arch=native -std=c++17 -DUSE_GPU_GDS cuda_v2.cu -lcufile -o cuda_v2

vulkan:
	$(GLSLC) -O use_gpu_v2.comp -o use_gpu_v2.spv
	$(CXX) -O3 -std=c++17 vulkan_v2.cpp -lvulkan -o vulkan_v2

clean:
	rm -f apple_silicon_v2 cuda_v2 vulkan_v2 use_gpu_v2.spv
