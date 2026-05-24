#include <iostream>
using namespace std;


__global__ void matrixAddition(int* A, int* B, int* C, int N){
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    int id = row*N+col;
    
    C[id] = A[id] + B[id];
}

int main(){
    int N = 256;

    int size = N*sizeof(int);

    dim3 threadsPerBlock(16,16);
    dim3 blocks(N/16,N/16);

    int *d_A,*d_B,*d_C;
    cudaMalloc(&d_A,size);
    cudaMalloc(&d_B,size);
    cudaMalloc(&d_C,size);

    int* h_A = new int[N*N];
    int* h_B = new int[N*N];
    int* h_C = new int[N*N];

    for(int i=0;i<N*N;i++){
        h_A[i] = i;
        h_B[i] = i*2;
    }
    cudaMemcpy(d_A,h_A,size,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,h_B,size,cudaMemcpyHostToDevice);

    matrixAddition<<<threadsPerBlock,blocks>>>(d_A,d_B,d_C,N);

    cudaMemcpy(h_C,d_C,size,cudaMemcpyDeviceToHost);

    for(int i=0;i<10;i++){
        cout<<h_A[i]<<"\n";
        cout<<h_B[i]<<"\n";
        cout<<h_C[i]<<"\n";
    } 
    
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    
    return 0;
}