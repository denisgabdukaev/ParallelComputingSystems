#include <iostream>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <mpi.h>

// Функция слияния массивов для одной фазы сортировки
void merge_arrays(int* local, int* received, int* result, int local_N, bool keep_small) {
    int i = 0, j = 0, k = 0;
    if (keep_small) {
        while (k < local_N) {
            if (local[i] < received[j]) result[k++] = local[i++];
            else result[k++] = received[j++];
        }
    }
    else {
        i = local_N - 1; j = local_N - 1; k = local_N - 1;
        while (k >= 0) {
            if (local[i] > received[j]) result[k--] = local[i--];
            else result[k--] = received[j--];
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 5000000; // размер массива
    int* array = nullptr;
    int* array_copy = nullptr;
    double seq_start, seq_end, par_start, par_end;

    // Последовательная часть 
    if (rank == 0) {
        array = new int[N];
        array_copy = new int[N];
        srand(time(0));
        for (int i = 0; i < N; ++i) {
            array[i] = rand() % 10000;
            array_copy[i] = array[i];
        }

        seq_start = MPI_Wtime();
        std::sort(array_copy, array_copy + N);
        seq_end = MPI_Wtime();

        std::cout << "\nSequential sort time: " << seq_end - seq_start << " sec." << std::endl;
    }

    // Параллельная часть 
    int local_N = N / size;
    int* local = new int[local_N];
    int* received = new int[local_N];
    int* temp = new int[local_N];

    MPI_Scatter(array, local_N, MPI_INT, local, local_N, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD); // синхронизация перед замером
    par_start = MPI_Wtime();

    std::sort(local, local + local_N); // локальная сортировка

    for (int i = 0; i < size; ++i) {
        if (i % 2 == 0) { // чётная фаза
            if (rank % 2 == 0 && rank < size - 1) {
                MPI_Sendrecv(local, local_N, MPI_INT, rank + 1, 0,
                    received, local_N, MPI_INT, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                merge_arrays(local, received, temp, local_N, true);
                std::copy(temp, temp + local_N, local);
            }
            else if (rank % 2 == 1) {
                MPI_Sendrecv(local, local_N, MPI_INT, rank - 1, 0,
                    received, local_N, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                merge_arrays(local, received, temp, local_N, false);
                std::copy(temp, temp + local_N, local);
            }
        }
        else { // нечётная фаза
            if (rank % 2 == 1 && rank < size - 1) {
                MPI_Sendrecv(local, local_N, MPI_INT, rank + 1, 0,
                    received, local_N, MPI_INT, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                merge_arrays(local, received, temp, local_N, true);
                std::copy(temp, temp + local_N, local);
            }
            else if (rank % 2 == 0 && rank > 0) {
                MPI_Sendrecv(local, local_N, MPI_INT, rank - 1, 0,
                    received, local_N, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                merge_arrays(local, received, temp, local_N, false);
                std::copy(temp, temp + local_N, local);
            }
        }
    }

    par_end = MPI_Wtime();

    MPI_Gather(local, local_N, MPI_INT, array, local_N, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // Проверка корректности сортировки
        bool sorted = true;
        for (int i = 1; i < N; ++i) {
            if (array[i] < array[i - 1]) { sorted = false; break; }
        }
        std::cout << "\nParallel sort time (" << size << " processes): " << par_end - par_start << " sec." << std::endl;
        std::cout << "Speedup: " << (seq_end - seq_start) / (par_end - par_start) << std::endl;
        std::cout << "Efficiency: " << ((seq_end - seq_start) / (par_end - par_start)) / size << std::endl;
        delete[] array;
        delete[] array_copy;
    }
    delete[] local; delete[] received; delete[] temp;

    MPI_Finalize();
    return 0;
}