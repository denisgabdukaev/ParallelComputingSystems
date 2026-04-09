#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <math.h>
#include <iostream>

#define N 1024          // Размер матрицы N x N
#define RUNS 3          // Количество замеров для каждого варианта

int main() {
    setlocale(LC_ALL, "ru");

    double* A, * B, * C_seq, * C_par;
    double start, end, best_time;
    int i, j, k;
    size_t matrix_size = N * N * sizeof(double);

    // Выделение памяти
    A = (double*)malloc(matrix_size);
    B = (double*)malloc(matrix_size);
    C_seq = (double*)malloc(matrix_size);
    C_par = (double*)malloc(matrix_size);

    if (A == NULL || B == NULL || C_seq == NULL || C_par == NULL) {
        printf("Ошибка выделения памяти!\n");
        return 1;
    }

    // Инициализация матриц случайными числами
    srand(42);
    printf("\nИнициализация матриц случайными числами...\n");
    for (i = 0; i < N * N; i++) {
        A[i] = (double)rand() / RAND_MAX;
        B[i] = (double)rand() / RAND_MAX;
    }
    printf("Инициализация завершена.\n");

    // === ПОСЛЕДОВАТЕЛЬНЫЙ ВАРИАНТ ===
    printf("\n=== Последовательный вариант ===\n");
    best_time = 1e9;

    for (int run = 0; run < RUNS; run++) {
        // Обнуление результирующей матрицы
        for (i = 0; i < N * N; i++) {
            C_seq[i] = 0.0;
        }

        start = omp_get_wtime();

        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                double sum = 0.0;
                for (k = 0; k < N; k++) {
                    sum += A[i * N + k] * B[k * N + j];
                }
                C_seq[i * N + j] = sum;
            }
        }

        end = omp_get_wtime();
        double elapsed = end - start;
        if (elapsed < best_time) best_time = elapsed;

        printf("  Запуск %d: время = %.4f сек\n", run + 1, elapsed);
    }
    double seq_time = best_time;
    printf("Лучшее время (последовательный): %.4f сек\n", seq_time);

    // === ПАРАЛЛЕЛЬНЫЙ ВАРИАНТ ===
    printf("\n=== Параллельный вариант ===\n");
    int threads[] = { 1, 2, 4, 8 };
    double par_times[4];

    for (int t = 0; t < 4; t++) {
        omp_set_num_threads(threads[t]);
        best_time = 1e9;

        printf("\n  Количество потоков = %d:\n", threads[t]);

        for (int run = 0; run < RUNS; run++) {
            // Обнуление результирующей матрицы
            for (i = 0; i < N * N; i++) {
                C_par[i] = 0.0;
            }

            start = omp_get_wtime();

#pragma omp parallel for private(j, k) collapse(2)
            for (i = 0; i < N; i++) {
                for (j = 0; j < N; j++) {
                    double sum = 0.0;
                    for (k = 0; k < N; k++) {
                        sum += A[i * N + k] * B[k * N + j];
                    }
                    C_par[i * N + j] = sum;
                }
            }

            end = omp_get_wtime();
            double elapsed = end - start;
            if (elapsed < best_time) best_time = elapsed;

            printf("    Запуск %d: время = %.4f сек\n", run + 1, elapsed);
        }
        par_times[t] = best_time;
    }

    // Освобождение памяти
    free(A);
    free(B);
    free(C_seq);
    free(C_par);

    return 0;
}