#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <iostream>

#define N 20000000      // 20 миллионов элементов
#define THRESHOLD 50000  // Порог для перехода на последовательную сортировку
#define RUNS 3           // Количество замеров для каждого варианта

// Функция обмена элементов
void swap(int* a, int* b) {
    int t = *a;
    *a = *b;
    *b = t;
}

// Разделение массива (опорный элемент - последний)
int partition(int arr[], int low, int high) {
    int pivot = arr[high];
    int i = (low - 1);

    for (int j = low; j <= high - 1; j++) {
        if (arr[j] < pivot) {
            i++;
            swap(&arr[i], &arr[j]);
        }
    }
    swap(&arr[i + 1], &arr[high]);
    return (i + 1);
}

// Последовательная быстрая сортировка
void quicksort_seq(int arr[], int low, int high) {
    if (low < high) {
        int pi = partition(arr, low, high);
        quicksort_seq(arr, low, pi - 1);
        quicksort_seq(arr, pi + 1, high);
    }
}

// Параллельная быстрая сортировка (с использованием вложенных параллельных секций)
void quicksort_par(int arr[], int low, int high) {
    if (low < high) {
        int pi = partition(arr, low, high);

        // Если подмассив достаточно большой - распараллеливаем
        if ((high - low) > THRESHOLD) {
#pragma omp parallel sections
            {
#pragma omp section
                quicksort_par(arr, low, pi - 1);

#pragma omp section
                quicksort_par(arr, pi + 1, high);
            }
        }
        else {
            // Для маленьких подмассивов - последовательная сортировка
            quicksort_seq(arr, low, pi - 1);
            quicksort_seq(arr, pi + 1, high);
        }
    }
}

// Проверка отсортированности массива
int is_sorted(int arr[], int n) {
    for (int i = 1; i < n; i++) {
        if (arr[i] < arr[i - 1]) return 0;
    }
    return 1;
}

// Копирование массива
void copy_array(int* dest, int* src, int n) {
    for (int i = 0; i < n; i++) {
        dest[i] = src[i];
    }
}

int main() {
    setlocale(LC_ALL, "ru");

    int* arr_original = NULL;
    int* arr_copy = NULL;
    double start, end, best_time;

    // Выделение памяти с проверкой
    arr_original = (int*)malloc(N * sizeof(int));
    arr_copy = (int*)malloc(N * sizeof(int));

    if (arr_original == NULL || arr_copy == NULL) {
        printf("Ошибка выделения памяти!\n");
        return 1;
    }

    // Заполнение случайными числами
    srand(42);
    printf("\nИнициализация массива случайными числами...\n");
    for (int i = 0; i < N; i++) {
        arr_original[i] = rand();
    }
    printf("Инициализация завершена.\n");

    // === ПОСЛЕДОВАТЕЛЬНЫЙ ВАРИАНТ ===
    printf("\n=== Последовательный вариант ===\n");
    best_time = 1e9;

    for (int run = 0; run < RUNS; run++) {
        copy_array(arr_copy, arr_original, N);

        start = omp_get_wtime();
        quicksort_seq(arr_copy, 0, N - 1);
        end = omp_get_wtime();

        double elapsed = end - start;
        if (elapsed < best_time) best_time = elapsed;

        printf("  Запуск %d: время = %.4f сек, отсортирован = %s\n",
            run + 1, elapsed, is_sorted(arr_copy, N) ? "да" : "нет");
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
            copy_array(arr_copy, arr_original, N);

            start = omp_get_wtime();
            quicksort_par(arr_copy, 0, N - 1);
            end = omp_get_wtime();

            double elapsed = end - start;
            if (elapsed < best_time) best_time = elapsed;
        }
        par_times[t] = best_time;
    }

    // Освобождение памяти
    free(arr_original);
    free(arr_copy);

    return 0;
}