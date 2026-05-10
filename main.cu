#include <iostream>
#include <cuComplex.h>
#include <cublas_v2.h>
#include <curand.h>
#include <curand_kernel.h>
#include <math.h>

const char* _cublasGetErrorEnum(cublasStatus_t error) {
    switch (error) {
        case CUBLAS_STATUS_SUCCESS:           return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:   return "CUBLAS_STATUS_NOT_INITIALIZED (Handle not created)";
        case CUBLAS_STATUS_ALLOC_FAILED:      return "CUBLAS_STATUS_ALLOC_FAILED (GPU memory limit?)";
        case CUBLAS_STATUS_INVALID_VALUE:     return "CUBLAS_STATUS_INVALID_VALUE (Check your matrix dims/pointers)";
        case CUBLAS_STATUS_ARCH_MISMATCH:     return "CUBLAS_STATUS_ARCH_MISMATCH (GPU too old for this function)";
        case CUBLAS_STATUS_MAPPING_ERROR:     return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED:  return "CUBLAS_STATUS_EXECUTION_FAILED (GPU kernel crash)";
        case CUBLAS_STATUS_INTERNAL_ERROR:    return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:     return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR:     return "CUBLAS_STATUS_LICENSE_ERROR";
    }
    return "<unknown>";
}
#define CHECK_CUBLAS(ans) { cublasAssert((ans), __FILE__, __LINE__); }
#define CHECK_CURAND(ans) { if((ans) != CURAND_STATUS_SUCCESS) { printf("cuRAND Error\n"); exit(1); } }

inline void cublasAssert(cublasStatus_t code, const char *file, int line, bool abort=true) {
   if (code != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "cuBLAS Error: %s %s %d\n", _cublasGetErrorEnum(code), file, line);
      if (abort) exit(code);
   }
}

__device__ void kron_two_vecs(cuComplex* ket1, cuComplex* ket2, cuComplex* res, int d1, int d2){
    // Compute the Kronecker product of two state vectors ket1 and ket2 and return it as a density matrix.
    // ket1: state vector for the first qudit (d)
    // ket2: state vector for the second qudit (d)
    // rho2: output density matrix (flattened)
    // d: dimension of each qudit
    for (int i=0; i<d1; i++){
        for (int j=0; j<d2; j++){
            res[i*d2 + j] = cuCmulf(ket1[i], ket2[j]);
        }
    }
}

__device__ void kron_prod(cuComplex ** kets, cuComplex * rho2, int n, int d, int dim){
    // Compute the Kronecker product of the state vectors in kets and return it as a density matrix.
    // kets: array of state vectors for each qudit (n x d)
    // rho2: output state vector
    // n: number of qubits
    // d: dimension of each qudit
    // dim: dimension of the state space (d^n)
    cuComplex * res;
    int d1=d,d2=d, res_d = d1*d2;
    res = new cuComplex[res_d];
    kron_two_vecs(kets[0], kets[1], res, d1, d2);
    for (int i=2; i<n; i++){
        cuComplex * res2 = new cuComplex[res_d*d];
        kron_two_vecs(res, kets[i], res2, res_d, d);
        res_d *= d;
        delete[] res;
        res = res2;
    }
    for (int i=0; i<dim; i++){
        rho2[i] = res[i];
    }
    delete[] res;

}

__device__ void generate_random_pure_product(cuComplex* rho2, int n, int d, int dim, int seq){
    // Generate a random pure product state and store it as a density matrix in rho2.
    // rho2: output density matrix (flattened)
    // dim: dimension of the state space (d^n)
    // n: number of qubits
    // d: dimension of each qudit
    cuComplex ** kets = new cuComplex*[n];
    curandState state;
    curand_init(1234ULL,seq, 0, &state);
    for(int i=0; i<n;i++){
        kets[i] = new cuComplex[d];
        float norm = 0.0f;
        for(int j=0;j<d;j++){
            kets[i][j] = make_cuComplex(curand_uniform(&state), curand_uniform(&state));
            norm += cuCrealf(cuCmulf(kets[i][j], cuConjf(kets[i][j])));
        }
        norm = sqrtf(norm);
        for(int j=0;j<d;j++){
            kets[i][j] = make_cuComplex(cuCrealf(kets[i][j]) / norm, cuCimagf(kets[i][j]) / norm);
        }
    }

    kron_prod(kets, rho2, n, d, dim);
    for(int i=0; i<n;i++){
        delete[] kets[i];
    }
    delete[] kets;

}

__device__ float presel(cuComplex* rho0, cuComplex* rho1, cuComplex* rho2, int n, int d, int dim){
    // Compute the preselection criterion for the Gilbert algorithm.
    // rho0: input density matrix (flattened)
    // rho1: current approximation of the CSS (flattened)
    int dim2 = dim*dim;
    cuComplex res = make_cuComplex(0.0f, 0.0f);
    cuComplex diff = make_cuComplex(0.0f, 0.0f);
    for (int i=0; i<dim2;i++){
            diff= cuCmulf(cuConjf(cuCsubf(rho0[i], rho1[i])), cuCsubf(rho2[i], rho1[i]));
            res = cuCaddf(res, diff);
    }
    
    return cuCrealf(res);
}

__device__ cuComplex * outerproduct(cuComplex* ket, int dim){
    // Compute the outer product of a state vector ket and return it as a density matrix.
    // ket: state vector (dim)
    // dim: dimension of the state space
    cuComplex * res = new cuComplex[dim*dim];
    for (int i=0; i<dim; i++){
        for (int j=0; j<dim; j++){
            res[j*dim + i] = cuCmulf(ket[i], cuConjf(ket[j]));
        }
    }
    return res;
}

__device__ float hsdistance(cuComplex * r1, cuComplex * r2, int dim){

    int dim2 = dim*dim;
    float res = 0.0f;
    for (int i=0; i<dim2; i++){
        res += powf(cuCrealf(cuCsubf(r1[i], r2[i])), 2) + powf(cuCimagf(cuCsubf(r1[i], r2[i])), 2);
    }
    return res;
}

__global__ void gilbert(cuComplex* rho0, cuComplex* rho1, int n, int d, int dim, int corrections, int max_trials){
    //Gilbert algorithm for approximating the Closest Separable State (CSS) to a given density matrix rho0.
    // rho0: input density matrix (flattened)
    // rho1: output density matrix (flattened)
    // dim: dimension of the state space (d^n)
    // n: number of qubits
    // d: dimension of each qudit 
    
    int corr = 0;
    int dim2 = dim*dim;
    cuComplex * rho2 = new cuComplex[dim];
    cuComplex* rho2_mat;
    int trials = 0;

    for (int i=0; i < dim; i++){
        rho1[i+i*dim] = rho0[i+i*dim];
    }
    float new_d=0.0f, old_d=0.0f;
    old_d = hsdistance(rho0, rho1, dim);
    generate_random_pure_product(rho2, n, d, dim, trials);
    rho2_mat = outerproduct(rho2, dim);
    float pre = presel(rho0, rho1, rho2_mat, n, d, dim);
    while(corr < corrections && trials < max_trials) {
        while(pre<=1e-8 && trials < max_trials){
            trials++;
            generate_random_pure_product(rho2, n, d, dim, trials);
            delete[] rho2_mat;
            rho2_mat = outerproduct(rho2, dim);
            pre = presel(rho0, rho1, rho2_mat, n, d, dim);
        }
        float p = pre/presel(rho2_mat, rho1, rho2_mat, n, d, dim);
        if (p<1. && p > 1e-8){

            for (int i=0; i<dim2; i++){
                rho1[i] = make_cuComplex(cuCrealf(rho1[i])*(1-p) + cuCrealf(rho2_mat[i])*p, cuCimagf(rho1[i])*(1-p) + cuCimagf(rho2_mat[i])*p);
            }
            new_d = hsdistance(rho0, rho1, dim);
            corr++;
            printf("Correction %d: Distance = %f\n", corr, new_d);
        }else{
            generate_random_pure_product(rho2, n, d, dim, trials);
            delete[] rho2_mat;
            rho2_mat = outerproduct(rho2, dim);
            trials++;

        }
        pre = presel(rho0, rho1, rho2_mat, n, d, dim);

    }

    delete[] rho2;
    delete[] rho2_mat;
}


int main() {
    int n = 2;
    int d = 2; // Size for a 2 qubit density matrix;
    int dim = pow(d, n); // Dimension of the state space
    printf("Dimension of the state space: %d\n", dim);
    size_t size = (dim) * (dim) * sizeof(cuComplex);

    // 1. Define host data (CPU): Bell state vector
    cuComplex bell_vec[dim] = { make_cuComplex(pow(0.5, 0.5), 0), make_cuComplex(0, 0), 
                         make_cuComplex(0, 0), make_cuComplex(pow(0.5, 0.5), 0) }; // Bell state

    // 2. Allocate device data (GPU)
    cuComplex *d_A, *d_B, *d_C, *d_D;
    cudaMalloc(&d_A, dim * sizeof(cuComplex));
    cudaMalloc(&d_B, dim * sizeof(cuComplex));
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_D, size);

    // 3. Copy data to GPU
    cudaMemcpy(d_A, bell_vec, dim * sizeof(cuComplex), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, bell_vec, dim * sizeof(cuComplex), cudaMemcpyHostToDevice); // Squaring Identity for demo
        
    cudaMemset(d_C, 0.0, size);
    cudaMemset(d_D, 0, size);
    // 4. Initialize cuBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);

    // Scalars for GEMM: C = alpha*A*B + beta*C
    cuComplex alpha = make_cuComplex(1.0f, 0.0f);
    cuComplex beta  = make_cuComplex(0.0f, 0.0f);

    // 5. Execute GEMM
    // cuBLAS is Column-Major by default! 
    CHECK_CUBLAS(cublasCgemm(handle, 
                CUBLAS_OP_N, CUBLAS_OP_C, 
                dim, dim, 1, 
                &alpha, 
                d_A, dim, 
                d_B, dim, 
                &beta, 
                d_C, dim));
    cudaDeviceSynchronize();
    // 6. Cleanup
    cublasDestroy(handle);
    cuComplex* h_rho = (cuComplex*)malloc(size);
    cudaMemcpy(h_rho, d_C, size, cudaMemcpyDeviceToHost);   

    printf("Density Matrix (%d x %d):\n", dim, dim);
    for (int row=0; row<dim; row++){
        for(int col=0; col<dim; col++){
            cuComplex val = h_rho[row+ col * dim];
            printf("(%f, %f) ", cuCrealf(val), cuCimagf(val));
        }
        printf("\n");
    }
    cudaMemset(d_B, 0.0, dim * sizeof(cuComplex));
    gilbert<<<1,1>>>(d_C, d_D, n, d, dim, 10, 1000000);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
        printf("Kernel error: %s\n", cudaGetErrorString(err));
    cudaMemcpy(h_rho, d_D, size, cudaMemcpyDeviceToHost); 

    printf("Density Matrix of the css (%d x %d):\n", dim, dim);
    for (int row=0; row<dim; row++){
        for(int col=0; col<dim; col++){
            cuComplex val = h_rho[row+ col * dim];
            printf("(%f, %f) ", cuCrealf(val), cuCimagf(val));
        }
        printf("\n");
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_D);
    free(h_rho);

    return 0;
}