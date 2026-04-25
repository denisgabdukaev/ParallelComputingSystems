#include <iostream>
#include <cstdlib>
#include <ctime>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 10000000; // размер массивов
    double* A = nullptr, * B = nullptr;
    double* sum = nullptr, * diff = nullptr, * prod = nullptr, * quot = nullptr;
    double seq_start, seq_end, par_start, par_end;

    // Последовательная часть 
    if (rank == 0) {
        A = new double[N];
        B = new double[N];
        sum = new double[N];
        diff = new double[N];
        prod = new double[N];
        quot = new double[N];
        srand(time(0));
        for (int i = 0; i < N; ++i) {
            A[i] = (rand() % 1000) / 10.0 + 1.0;
            B[i] = (rand() % 1000) / 10.0 + 1.0;
        }

        seq_start = MPI_Wtime();
        for (int i = 0; i < N; ++i) {
            sum[i] = A[i] + B[i];
            diff[i] = A[i] - B[i];
            prod[i] = A[i] * B[i];
            quot[i] = A[i] / B[i];
        }
        seq_end = MPI_Wtime();

        std::cout << "\nSequential time: " << seq_end - seq_start << " sec." << std::endl;
    }

    // Параллельная часть 
    int local_N = N / size;
    double* local_A = new double[local_N];
    double* local_B = new double[local_N];
    double* local_sum = new double[local_N];
    double* local_diff = new double[local_N];
    double* local_prod = new double[local_N];
    double* local_quot = new double[local_N];

    MPI_Barrier(MPI_COMM_WORLD); // синхронизация перед замером
    par_start = MPI_Wtime();

    MPI_Scatter(A, local_N, MPI_DOUBLE, local_A, local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatter(B, local_N, MPI_DOUBLE, local_B, local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_N; ++i) {
        local_sum[i] = local_A[i] + local_B[i];
        local_diff[i] = local_A[i] - local_B[i];
        local_prod[i] = local_A[i] * local_B[i];
        local_quot[i] = local_A[i] / local_B[i];
    }

    MPI_Gather(local_sum, local_N, MPI_DOUBLE, sum, local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(local_diff, local_N, MPI_DOUBLE, diff, local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(local_prod, local_N, MPI_DOUBLE, prod, local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(local_quot, local_N, MPI_DOUBLE, quot, local_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    par_end = MPI_Wtime();

    if (rank == 0) {
        std::cout << "\nParallel time (" << size << " processes): " << par_end - par_start << " sec." << std::endl;
        std::cout << "Speedup: " << (seq_end - seq_start) / (par_end - par_start) << std::endl;
        std::cout << "Efficiency: " << ((seq_end - seq_start) / (par_end - par_start)) / size << std::endl;

        delete[] A; delete[] B;
        delete[] sum; delete[] diff; delete[] prod; delete[] quot;
    }
    delete[] local_A; delete[] local_B;
    delete[] local_sum; delete[] local_diff; delete[] local_prod; delete[] local_quot;

    MPI_Finalize();
    return 0;
}