#include <iostream>
#include <cstdlib>
#include <ctime>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 100000000; // размер массива
    int* array = nullptr;
    double seq_start, seq_end, par_start, par_end;

    // Последовательная часть
    if (rank == 0) {
        array = new int[N];
        srand(time(0));
        for (int i = 0; i < N; ++i) array[i] = rand() % 100;

        seq_start = MPI_Wtime();
        long long seq_sum = 0;
        for (int i = 0; i < N; ++i) seq_sum += array[i];
        seq_end = MPI_Wtime();

        std::cout << "\nSequential sum: " << seq_sum << std::endl;
        std::cout << "Sequential time: " << seq_end - seq_start << " sec." << std::endl;
    }

    // Параллельная часть 
    int local_N = N / size;
    int* local_array = new int[local_N];

    MPI_Barrier(MPI_COMM_WORLD); // синхронизация перед замером
    par_start = MPI_Wtime();

    MPI_Scatter(array, local_N, MPI_INT, local_array, local_N, MPI_INT, 0, MPI_COMM_WORLD);

    long long local_sum = 0;
    for (int i = 0; i < local_N; ++i) local_sum += local_array[i];

    long long global_sum = 0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    par_end = MPI_Wtime();

    if (rank == 0) {
        std::cout << "\nParallel sum: " << global_sum << std::endl;
        std::cout << "Parallel time (" << size << " processes): " << par_end - par_start << " sec." << std::endl;
        std::cout << "Speedup: " << (seq_end - seq_start) / (par_end - par_start) << std::endl;
        std::cout << "Efficiency: " << ((seq_end - seq_start) / (par_end - par_start)) / size << std::endl;
        delete[] array;
    }
    delete[] local_array;

    MPI_Finalize();
    return 0;
}