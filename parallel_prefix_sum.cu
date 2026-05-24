#include <iostream>
using namespace std;

__global__ void parallel_prefix_sum_single_block(int* input){
    int tid = threadIdx.x;
    // Upsweep
    for(int stride=1;stride<blockDim.x;stride*=2){
        __syncthreads();
        int index = 2*(tid+1)*stride-1;
        if(index<blockDim.x){
            input[index]+=input[index-stride];
        }
    }
    // 0 1 2 3 4 5 6 7 
    // 1 3 5 7  stride=1 2*1*(tid+1)-1
    // 3 7
    // 7
    // Downsweep

    if(tid==0){
        input[blockDim.x-1]=0;
    }

    for(int stride=blockDim.x; stride>0;stride/=2){
        __syncthreads();
        int index = 2*(tid+1)*stride-1;
        int temp = input[index-stride];
        input[index-stride]=input[index];
        input[index]+=temp;
    }
}

__global__ void make_inclusive(int* input,int* output){
    int tid = blockDim.x*blockIdx.x+threadIdx.x;
    output[tid]+=input[tid];
}

__global__ void parallel_prefix_sum(int* input,int* output,int* blockSums,int n){
    int tid = threadIdx.x;
    int gid = blockDim.x*blockIdx.x+tid;

    extern __shared__ int temp[];

    if(gid<n){
        temp[tid]=input[gid];
    }
    else{
        temp[tid]=0;
    }
    __syncthreads();

    for(int stride=1;stride<blockDim.x;stride*=2){
        int index = 2*stride*(tid+1) - 1;
        if(index<blockDim.x){
            temp[index]+=temp[index-stride];
        }
        __syncthreads();
    }
    if(tid==0){
        //blockSums[blockDim.x-1]=temp[blockDim.x-1];
        temp[blockDim.x-1]=0;
    }
    __syncthreads();
    for(int stride=blockDim.x;stride>0;stride/=2){
        int index = 2*stride*(tid+1)-1;
        int t = temp[index-stride];
        temp[index-stride]=temp[index];
        temp[index]+=t;
        __syncthreads();
    }
    if(tid==blockDim.x-1){
        blockSums[gid]=input[gid]+temp[tid];
    }
    if(gid<n){
        output[gid]=input[gid]+temp[tid];
    }
}

__global__ void blockSums_parallel(int* blockSums,int* scannedBlockSums){
    int tid = threadIdx.x;

    for(int stride=1;stride<blockDim.x;stride*=2){
        __syncthreads();
        int idx = 2*stride*(tid+1)-1;
        if(idx<blockDim.x){
            blockSums[idx]+=blockSums[idx-stride];
        }
    }

    if(tid==0) blockSums[blockDim.x-1]=0;

    for(int stride=blockDim.x;stride>0;stride/=2){
        __syncthreads();
        int idx = 2*stride*(tid+1)-1;
        if(idx<blockDim.x){
            int temp = blockSums[idx-stride];
            blockSums[idx-stride]=blockSums[idx];
            blockSums[idx]+=temp;
            scannedBlockSums[idx]=blockSums[idx];
            scannedBlockSums[idx-stride]=blockSums[idx-stride];
        }
    }
}

__global__ void add_offset(int* output, int* scannedBlockSums){
    int tid = blockDim.x*blockIdx.x+threadIdx.x;
    output[tid] += scannedBlockSums[tid];
}

int main(){
    int n = 8;
    int threadsPerBlock = 4;
    int blocks = 2;
    int size = n*sizeof(int);

    int* h_a = new int[n];
    int* h_b = new int[n];
    for(int i=0;i<n;i++){
        h_a[i]=i+1;
        cout<<h_a[i]<<" ";
    }
    cout<<endl;
    int *d_a,*d_b, *d_c, *d_d;

    cudaMalloc(&d_a,size);
    cudaMalloc(&d_b,size);
    cudaMalloc(&d_c,size);
    cudaMalloc(&d_d,size);

    cudaMemcpy(d_a,h_a,size,cudaMemcpyHostToDevice);
    parallel_prefix_sum<<<blocks,threadsPerBlock,threadsPerBlock * sizeof(int)>>>(d_a,d_b,d_c,n);
    //make_inclusive<<<blocks,threadsPerBlock>>>(d_a,d_b);
    cudaMemcpy(h_b,d_b,size,cudaMemcpyDeviceToHost);
    for(int i=0;i<n;i++){
        cout<<h_b[i]<<" ";
    }
    cout<<endl;

    blockSums_parallel<<<1,n>>>(d_c,d_d);
    //cudaDeviceSynchronize();
    
    
    add_offset<<<blocks,threadsPerBlock>>>(d_b,d_d);
    cudaMemcpy(h_b,d_b,size,cudaMemcpyDeviceToHost);
    

    for(int i=0;i<n;i++){
        cout<<h_b[i]<<" ";
    }
    cout<<endl;

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaFree(d_d);

    free(h_a);
    free(h_b);

    return 0;
}