#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <iostream>

#define N 50000000      // 50 миллионов элементов
#define RUNS 3          // Количество замеров для каждого варианта

int main() {
    setlocale(LC_ALL, "ru");

    double* A, * B, * C_add, * C_sub, * C_mul, * C_div;
    double start, end, best_time;

    // Выделение памяти
    A = (double*)malloc(N * sizeof(double));
    B = (double*)malloc(N * sizeof(double));
    C_add = (double*)malloc(N * sizeof(double));
    C_sub = (double*)malloc(N * sizeof(double));
    C_mul = (double*)malloc(N * sizeof(double));
    C_div = (double*)malloc(N * sizeof(double));

    if (A == NULL || B == NULL || C_add == NULL ||
        C_sub == NULL || C_mul == NULL || C_div == NULL) {
        printf("Ошибка выделения памяти!\n");
        return 1;
    }

    // Заполнение массивов случайными числами
    srand(42);
    printf("\nИнициализация массивов случайными числами...\n");
    for (int i = 0; i < N; i++) {
        A[i] = (double)rand() / RAND_MAX + 0.1;  // +0.1 для избежания деления на 0
        B[i] = (double)rand() / RAND_MAX + 0.1;
    }
    printf("Инициализация завершена.\n");

    // === ПОСЛЕДОВАТЕЛЬНЫЙ ВАРИАНТ ===
    printf("\n=== Последовательный вариант ===\n");
    best_time = 1e9;

    for (int run = 0; run < RUNS; run++) {
        start = omp_get_wtime();
        for (int i = 0; i < N; i++) {
            C_add[i] = A[i] + B[i];
            C_sub[i] = A[i] - B[i];
            C_mul[i] = A[i] * B[i];
            C_div[i] = A[i] / B[i];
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
            start = omp_get_wtime();

#pragma omp parallel for
            for (int i = 0; i < N; i++) {
                C_add[i] = A[i] + B[i];
                C_sub[i] = A[i] - B[i];
                C_mul[i] = A[i] * B[i];
                C_div[i] = A[i] / B[i];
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
    free(C_add);
    free(C_sub);
    free(C_mul);
    free(C_div);

    return 0;
}