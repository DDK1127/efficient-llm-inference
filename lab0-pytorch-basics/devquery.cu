#include <cstdio>
#include <cuda_runtime.h>
int main() {
    int dev = 0, v;
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, dev);
    printf("Name                 : %s\n", p.name);
    cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev); printf("Compute capability   : %d.", v);
    cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMinor, dev); printf("%d\n", v);
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);    printf("SM count             : %d\n", v);
    cudaDeviceGetAttribute(&v, cudaDevAttrClockRate, dev);              printf("SM clock (peak)      : %d MHz\n", v / 1000);
    cudaDeviceGetAttribute(&v, cudaDevAttrMemoryClockRate, dev);        printf("Memory clock         : %d MHz\n", v / 1000);
    cudaDeviceGetAttribute(&v, cudaDevAttrGlobalMemoryBusWidth, dev);   printf("Memory bus width     : %d bit\n", v);
    cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev);            printf("L2 cache             : %d KB\n", v / 1024);
    printf("Global memory        : %.1f GB\n", p.totalGlobalMem / 1e9);
    return 0;
}
