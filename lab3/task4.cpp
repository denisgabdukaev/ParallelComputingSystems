#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 1200; // размер матрицы (должен делитьс€ на size)
    int rows_per_proc = N / size;
    double* full_matrix = nullptr;
    double* local_matrix = new double[rows_per_proc * N];
    double* local_inverse = new double[rows_per_proc * N];
    double* row_k = new double[N];
    double* inv_row_k = new double[N];
    double* transposed_block = new double[rows_per_proc * N];
    double seq_start, seq_end, par_start, par_end;

    // ѕоследовательна€ часть
    if (rank == 0) {
        full_matrix = new double[N * N];
        srand(time(0));
        for (int i = 0; i < N * N; ++i) full_matrix[i] = (rand() % 100) / 10.0 + 1.0;

        double* seq_matrix = new double[N * N];
        double* seq_inverse = new double[N * N];
        std::copy(full_matrix, full_matrix + N * N, seq_matrix);

        // »нициализаци€ единичной матрицы
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                seq_inverse[i * N + j] = (i == j) ? 1.0 : 0.0;

        // ѕоследовательное обращение методом √аусса-∆ордана
        seq_start = MPI_Wtime();
        for (int k = 0; k < N; ++k) {
            double pivot = seq_matrix[k * N + k];
            for (int j = 0; j < N; ++j) {
                seq_matrix[k * N + j] /= pivot;
                seq_inverse[k * N + j] /= pivot;
            }
            for (int i = 0; i < N; ++i) {
                if (i == k) continue;
                double factor = seq_matrix[i * N + k];
                for (int j = 0; j < N; ++j) {
                    seq_matrix[i * N + j] -= factor * seq_matrix[k * N + j];
                    seq_inverse[i * N + j] -= factor * seq_inverse[k * N + j];
                }
            }
        }

        // ѕоследовательное транспонирование
        double* seq_transposed = new double[N * N];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                seq_transposed[j * N + i] = seq_inverse[i * N + j];
        seq_end = MPI_Wtime();

        std::cout << "\nSequential time (inverse + transpose): " << seq_end - seq_start << " sec." << std::endl;

        delete[] seq_matrix;
        delete[] seq_inverse;
        delete[] seq_transposed;
    }

    // –ассылка исходной матрицы блоками строк
    if (rank == 0) {
        MPI_Scatter(full_matrix, rows_per_proc * N, MPI_DOUBLE,
            local_matrix, rows_per_proc * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
    else {
        MPI_Scatter(nullptr, 0, MPI_DATATYPE_NULL,
            local_matrix, rows_per_proc * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // »нициализаци€ единичной матрицы дл€ обратной (локальные строки)
    for (int i = 0; i < rows_per_proc; ++i) {
        int global_row = rank * rows_per_proc + i;
        for (int j = 0; j < N; ++j) {
            local_inverse[i * N + j] = (global_row == j) ? 1.0 : 0.0;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD); // синхронизаци€ перед замером
    par_start = MPI_Wtime();

    for (int k = 0; k < N; ++k) {
        int owner = k / rows_per_proc;
        int local_row = k % rows_per_proc;

        if (rank == owner) {
            double pivot = local_matrix[local_row * N + k];
            for (int j = 0; j < N; ++j) {
                row_k[j] = local_matrix[local_row * N + j] / pivot;
                inv_row_k[j] = local_inverse[local_row * N + j] / pivot;
            }
        }
        MPI_Bcast(row_k, N, MPI_DOUBLE, owner, MPI_COMM_WORLD);
        MPI_Bcast(inv_row_k, N, MPI_DOUBLE, owner, MPI_COMM_WORLD);

        for (int i = 0; i < rows_per_proc; ++i) {
            int global_row = rank * rows_per_proc + i;
            if (global_row == k) {
                if (rank == owner) {
                    for (int j = 0; j < N; ++j) {
                        local_matrix[i * N + j] = row_k[j];
                        local_inverse[i * N + j] = inv_row_k[j];
                    }
                }
                continue;
            }
            double factor = local_matrix[i * N + k];
            for (int j = 0; j < N; ++j) {
                local_matrix[i * N + j] -= factor * row_k[j];
                local_inverse[i * N + j] -= factor * inv_row_k[j];
            }
        }
    }

    // “ранспонирование обратной матрицы через Alltoall
    MPI_Alltoall(local_inverse, rows_per_proc * rows_per_proc, MPI_DOUBLE,
        transposed_block, rows_per_proc * rows_per_proc, MPI_DOUBLE, MPI_COMM_WORLD);

    par_end = MPI_Wtime();

    if (rank == 0) {
        std::cout << "\nParallel time (" << size << " processes): " << par_end - par_start << " sec." << std::endl;
        std::cout << "Speedup: " << (seq_end - seq_start) / (par_end - par_start) << std::endl;
        std::cout << "Efficiency: " << ((seq_end - seq_start) / (par_end - par_start)) / size << std::endl;
        delete[] full_matrix;
    }

    delete[] local_matrix; delete[] local_inverse;
    delete[] row_k; delete[] inv_row_k; delete[] transposed_block;

    MPI_Finalize();
    return 0;
}