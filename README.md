# GPU Computing with CUDA

This repository contains my coursework, weekly assignments, and CUDA implementations from the GPU Computing with CUDA course at TU Berlin.

The course focuses on parallel programming, GPU architecture, CUDA kernel development, and performance optimization using NVIDIA GPUs.

---

## Topics Covered

- CUDA Programming Fundamentals
- GPU Architecture Basics
- CUDA Kernels & Thread Hierarchy
- Parallel Vector Addition
- Tiled Matrix Multiplication
- Parallel Prefix Sum (Scan)
- Parallel Reduction Algorithms
- Stream-Based Concurrency
- CPU vs GPU Performance Benchmarking

---

## Implementations

### 01 — Parallel Vector Addition
Implementation of vector addition using CUDA kernels and GPU thread parallelism.

Concepts:
- CUDA kernels
- Grid and block configuration
- Thread indexing
- GPU memory allocation

---

### 02 — Tiled Matrix Multiplication
Optimized matrix multiplication using shared memory tiling.

Concepts:
- Shared memory
- Memory coalescing
- Tile-based optimization
- Synchronization with `__syncthreads()`

---

### 03 — Parallel Prefix Sum (Scan)
Implementation of parallel scan algorithms for efficient cumulative computations.

Concepts:
- Inclusive/Exclusive scan
- Parallel tree-based computation
- Synchronization
- Work-efficient algorithms

---

### 04 — Reduction Algorithms
Parallel reduction for efficient summation and aggregation on GPU.

Concepts:
- Tree reduction
- Warp divergence reduction
- Shared memory optimization
- Kernel optimization

---

### 05 — Stream-Based Concurrency
Using CUDA streams for asynchronous execution and overlapping computation with memory transfers.

Concepts:
- CUDA streams
- Asynchronous memory copy
- Concurrent kernel execution
- GPU utilization optimization

---

## Technologies Used

- CUDA
- C++
- NVIDIA GPU Programming
- Linux
- Makefile / CMake
- Nsight Tools

---
