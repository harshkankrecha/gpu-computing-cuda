#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
using namespace std;

#define CHECK_CUDA(call)                                        \
    if ((call) != cudaSuccess)                                  \
    {                                                           \
        std::cerr << "CUDA error at " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE);                                     \
    }

const int NUM_MATRICES = 4; // Number of matrix multiplications
const int MATRIX_SIZE = 4;
const int TILE_SIZE = 2;
const int NUM_STREAMS = 4;

// Simple kernel for matrix multiplication
__global__ void matrixMultiplyKernel(const float *A, const float *B, float *C, int n)
{
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;

    if (row < n && col < n)
    {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k)
        {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// Tiled kernel for matrix multiplication
__global__ void matrixMultiplyKernelTiled(const float *A, const float *B, float *C, int N)
{
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row = blockIdx.y*blockDim.y+ty;
    int col = blockIdx.x*blockDim.x+tx;
    int n = blockDim.x;
    __shared__ float sm_a[TILE_SIZE][TILE_SIZE];
    __shared__ float sm_b[TILE_SIZE][TILE_SIZE];

    if(row<N && col<N){
        float temp=0;
        for(int i=0;i<N;i+=n){
            sm_a[ty][tx] = A[row*N+i+tx];
            sm_b[ty][tx] = B[(i+ty)*N+col];
            __syncthreads();
            for(int j=0;j<n;j++){
                temp+=sm_a[ty][j]*sm_b[j][tx];
            }
            __syncthreads();
        }
        C[row*N+col]=temp;
    }

}

void matrixMultiplyNoStreams()
{
    // Host and device pointers
    float *h_A[NUM_MATRICES], *h_B[NUM_MATRICES], *h_C[NUM_MATRICES];
    float *d_A[NUM_MATRICES], *d_B[NUM_MATRICES], *d_C[NUM_MATRICES];

    for (int i = 0; i < NUM_MATRICES; i++)
    {
        h_A[i] = (float *)malloc(MATRIX_SIZE * MATRIX_SIZE * sizeof(float));
        h_B[i] = (float *)malloc(MATRIX_SIZE * MATRIX_SIZE * sizeof(float));
        h_C[i] = (float *)malloc(MATRIX_SIZE * MATRIX_SIZE * sizeof(float));

        // Initialize example matrices with random numbers
        for (int j = 0; j < MATRIX_SIZE * MATRIX_SIZE; j++)
        {
            // pick testing values, that allow us to compute the expected result on the CPU cheaply
            h_A[i][j] = 1.0f;
            h_B[i][j] = 0.01f;
            h_C[i][j] = 0.0f;
        }

        CHECK_CUDA(cudaMalloc(&d_A[i], MATRIX_SIZE * MATRIX_SIZE * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_B[i], MATRIX_SIZE * MATRIX_SIZE * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_C[i], MATRIX_SIZE * MATRIX_SIZE * sizeof(float)));

        // Copy matrices A and B to the device
        CHECK_CUDA(cudaMemcpy(d_A[i], h_A[i], MATRIX_SIZE * MATRIX_SIZE * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B[i], h_B[i], MATRIX_SIZE * MATRIX_SIZE * sizeof(float), cudaMemcpyHostToDevice));

        // Launch matrix multiplication kernel
        dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
        dim3 blocksPerGrid(MATRIX_SIZE/TILE_SIZE, MATRIX_SIZE/TILE_SIZE);

        std::cout << "Launch kernel with " << blocksPerGrid.x * blocksPerGrid.y << " blocks each with " << threadsPerBlock.x * threadsPerBlock.y << " threads\n";
        // matrixMultiplyKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A[i], d_B[i], d_C[i], MATRIX_SIZE);
        matrixMultiplyKernelTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A[i], d_B[i], d_C[i], MATRIX_SIZE);
        CHECK_CUDA(cudaGetLastError());

        // Copy results back to the host
        CHECK_CUDA(cudaMemcpy(h_C[i], d_C[i], MATRIX_SIZE * MATRIX_SIZE * sizeof(float), cudaMemcpyDeviceToHost));

        // Verify results
        double eps = 1.e-6;  // machine zero
        for (int j = 0; j < MATRIX_SIZE * MATRIX_SIZE; j++) {
            double abs_err = fabs(h_C[i][j] - (MATRIX_SIZE * 0.01f));
            double dot_length = MATRIX_SIZE;
            double abs_val = fabs(h_C[i][j]);
            double rel_err = abs_err / abs_val / dot_length;

            if (rel_err > eps) {
                printf("Error! Matrix[%05d]=%.8f, ref=%.8f error term is > %E\n",
                    j, h_C[i][j], MATRIX_SIZE * 0.01f, eps);
            }
        }

        // Cleanup
        free(h_A[i]);
        free(h_B[i]);
        free(h_C[i]);
        cudaFree(d_A[i]);
        cudaFree(d_B[i]);
        cudaFree(d_C[i]);
    }
}

void matrixMultiplyWithStreams()
{
    // Host and device pointers
    float *h_A[NUM_MATRICES], *h_B[NUM_MATRICES], *h_C[NUM_MATRICES];
    float *d_A[NUM_MATRICES], *d_B[NUM_MATRICES], *d_C[NUM_MATRICES];

    cudaStream_t streams[NUM_STREAMS];

    size_t size = MATRIX_SIZE * MATRIX_SIZE * sizeof(float);

    // Launch matrix multiplication kernel
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid(MATRIX_SIZE/TILE_SIZE, MATRIX_SIZE/TILE_SIZE);

    for(int i=0;i<NUM_MATRICES;i++){
        cudaMallocHost(&h_A[i],size);
        cudaMallocHost(&h_B[i],size);
        cudaMallocHost(&h_C[i],size);
        for(int j=0;j<MATRIX_SIZE*MATRIX_SIZE;j++){
            h_A[i][j] = 1.0f;
            h_B[i][j] = 0.01f;
            h_C[i][j] = 0.0f;
        }
    }

    for(int i=0;i<NUM_STREAMS;i++){
        cudaStreamCreate(&streams[i]);
    }

    for(int i=0;i<NUM_MATRICES;i++){
        cudaMalloc(&d_A[i],size);
        cudaMalloc(&d_B[i],size);
        cudaMalloc(&d_C[i],size);
    }
    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    for(int i=0;i<NUM_MATRICES;i++){
        int streamIdx = i%NUM_STREAMS;
        cudaStream_t stream = streams[streamIdx];

        cudaMemcpyAsync(d_A[i],h_A[i],size,cudaMemcpyHostToDevice,stream);
        cudaMemcpyAsync(d_B[i],h_B[i],size,cudaMemcpyHostToDevice,stream);

        matrixMultiplyKernelTiled<<<blocksPerGrid,threadsPerBlock,0,stream>>>(d_A[i],d_B[i],d_C[i],MATRIX_SIZE);
    
        cudaMemcpyAsync(h_C[i],d_C[i],size,cudaMemcpyDeviceToHost,stream);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float time;
    cudaEventElapsedTime(&time,start,stop);

    for(int i=0;i<NUM_STREAMS;i++){
        cudaStreamSynchronize(streams[i]);
    }

    // Verify results (slow! use only for debugging)
    // for (int i = 0; i < NUM_MATRICES; i++)
    // {
    //     std::cout << "Matrix C[" << i << "]:" << std::endl;
    //     for (int row = 0; row < MATRIX_SIZE; row++)
    //     {
    //         for (int col = 0; col < MATRIX_SIZE; col++)
    //         {
    //             std::cout << h_C[i][row * MATRIX_SIZE + col] << " ";
    //         }
    //         std::cout << std::endl;
    //     }
    // }
    cout<<"Time taken: "<< time/1000 << "s"<<endl;

    for(int i=0;i<NUM_MATRICES;i++){
        cudaFree(d_A[i]);
        cudaFree(d_B[i]);
        cudaFree(d_C[i]);

        cudaFreeHost(h_A[i]);
        cudaFreeHost(h_B[i]);
        cudaFreeHost(h_C[i]);
    }

    for(int i=0;i<NUM_STREAMS;i++){
        cudaStreamDestroy(streams[i]);
    }
}

int main()
{
    matrixMultiplyWithStreams();
    //matrixMultiplyNoStreams();
    return EXIT_SUCCESS;
}
