#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <iostream>

#define N 500000000  // 500 миллионов элементов
#define RUNS 5       // Количество замеров для каждого варианта

int main() {
    setlocale(LC_ALL, "ru");
    double* arr = (double*)malloc(N * sizeof(double));
    double sum_seq = 0.0, sum_par = 0.0;
    double start, end, best_time;

    // Заполнение массива случайными числами
    srand(42);
    printf("\nИнициализация массива случайными числами...\n");
    for (int i = 0; i < N; i++) {
        arr[i] = (double)rand() / RAND_MAX;
    }
    printf("Инициализация завершена.\n");

    // === ПОСЛЕДОВАТЕЛЬНЫЙ ВАРИАНТ ===
    printf("\n=== Последовательный вариант ===\n");
    best_time = 1e9;
    for (int run = 0; run < RUNS; run++) {
        sum_seq = 0.0;
        start = omp_get_wtime();
        for (int i = 0; i < N; i++) {
            sum_seq += arr[i];
        }
        end = omp_get_wtime();
        double elapsed = end - start;
        if (elapsed < best_time) best_time = elapsed;
        printf("  Запуск %d: время = %.4f сек, сумма = %.2f\n", run + 1, elapsed, sum_seq);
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
            sum_par = 0.0;
            start = omp_get_wtime();
#pragma omp parallel for reduction(+:sum_par) schedule(static)
            for (int i = 0; i < N; i++) {
                sum_par += arr[i];
            }
            end = omp_get_wtime();
            double elapsed = end - start;
            if (elapsed < best_time) best_time = elapsed;
            printf("    Запуск %d: время = %.4f сек, сумма = %.2f\n", run + 1, elapsed, sum_par);
        }
        par_times[t] = best_time;
    }

    free(arr);
    return 0;
}