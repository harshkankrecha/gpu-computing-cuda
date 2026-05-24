#include <iostream>
using namespace std;

__global__ void matrixmul(int* d_ma, int* d_mb, int* d_mc, int N){
    int row = blockIdx.x*blockDim.x+threadIdx.x;
    int col = blockIdx.y*blockDim.y+threadIdx.y;
    
    if((row<N) && (col<N)){
        int temp = 0;
        
    for(int i=0;i<N;i++){
        temp+= d_ma[row*N+i]*d_mb[i*N+col];
    }
    d_mc[row*N+col]=temp;
    }
    
}

__global__ void tiles_matrixmul(int* d_ma, int* d_mb, int* d_mc, int N,int sm_size){
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row = blockIdx.y*blockDim.y+ty;
    int col = blockIdx.x*blockDim.x+tx;
    int n = blockDim.x;
    __shared__ int sm_a[sm_size];
    __shared__ int sm_b[sm_size];

    if(row<N && col<N){
        int temp=0;
        for(int i=0;i<N;i+=n){
            sm_a[ty*N+tx] = d_ma[row*N+i+tx];
            sm_b[ty*N+tx] = d_mb[(i+ty)*N+col];
            __syncthreads();


            for(int j=0;j<n;j++){
                temp+=sm_a[ty*N+j]*sm_b[j*N+tx];
            }
            __syncthreads();
        }
        d_mc[row*N+col]=temp;
    }
    
}

int main(){
    int N = 3;
    int size = N*N*sizeof(int);
    dim3 threadPerBlock(3,3);
    dim3 blocks(1,1);

    int* h_a = new int[N*N];
    int* h_b = new int[N*N];
    int* h_c = new int[N*N];

    for(int i=0;i<N*N;i++){
        h_a[i]=1;
        h_b[i]=2;
    }

    int *d_a,*d_b,*d_c;

    cudaMalloc(&d_a,size);
    cudaMalloc(&d_b,size);
    cudaMalloc(&d_c,size);

    cudaMemcpy(d_a,h_a,size,cudaMemcpyHostToDevice);
    cudaMemcpy(d_b,h_b,size,cudaMemcpyHostToDevice);

    

    matrixmul<<<blocks,threadPerBlock>>>(d_a,d_b,d_c,N);

    cudaMemcpy(h_c,d_c,size,cudaMemcpyDeviceToHost);

    for(int i=0;i<N*N;i++){
        //cout<<h_a[i]<<" "<<h_b[i]<<endl;
        cout<<h_c[i]<<endl;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    delete[] h_a;
    delete[] h_b;
    delete[] h_c;

    return 0;
}