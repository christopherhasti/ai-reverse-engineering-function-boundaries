/* Demo program for the live presentation.
 * Contains the situations that make function-boundary detection hard:
 *   - a no-return function (die)        -> next function is not preceded by `ret`
 *   - several returns in one function   -> `ret` in the middle of a function
 *   - a switch (jump table) and loops   -> alignment padding *inside* functions at -O2
 *   - functions only called through a pointer table (never a direct `call` target)
 *   - recursion and a tiny leaf function
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*op_fn)(int, int);

__attribute__((noreturn, noinline)) static void die(const char *msg) {
    fprintf(stderr, "fatal: %s\n", msg);
    exit(1);
}

__attribute__((noinline)) static int add(int a, int b) { return a + b; }
__attribute__((noinline)) static int sub(int a, int b) { return a - b; }
__attribute__((noinline)) static int mul(int a, int b) { return a * b; }
__attribute__((noinline)) static int divide(int a, int b) {
    if (b == 0) die("division by zero");
    return a / b;
}

static op_fn OPS[] = {add, sub, mul, divide};

__attribute__((noinline)) int classify(int x) {      /* several returns */
    if (x < 0) return -1;
    if (x == 0) return 0;
    if (x < 10) return 1;
    if (x < 100) return 2;
    return 3;
}

__attribute__((noinline)) long fib(int n) {           /* recursion */
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}

__attribute__((noinline)) const char *day_name(int d) { /* switch -> jump table */
    switch (d) {
    case 0: return "Sun"; case 1: return "Mon"; case 2: return "Tue";
    case 3: return "Wed"; case 4: return "Thu"; case 5: return "Fri";
    case 6: return "Sat"; default: return "???";
    }
}

__attribute__((noinline)) unsigned checksum(const char *s) {  /* loop */
    unsigned h = 5381;
    while (*s) h = h * 33 ^ (unsigned char)*s++;
    return h;
}

__attribute__((noinline)) void bubble_sort(int *a, int n) {   /* nested loops */
    for (int i = 0; i < n; i++)
        for (int j = 0; j + 1 < n - i; j++)
            if (a[j] > a[j + 1]) { int t = a[j]; a[j] = a[j + 1]; a[j + 1] = t; }
}

int main(int argc, char **argv) {
    int arr[] = {5, 3, 9, 1, 7};
    bubble_sort(arr, 5);
    for (int i = 0; i < 4; i++) printf("op%d(12,4) = %d\n", i, OPS[i](12, 4));
    printf("fib(20)=%ld class=%d day=%s sum=%u min=%d\n", fib(20), classify(argc * 42),
           day_name(argc + 2), checksum(argv[0]), arr[0]);
    if (argc > 5) die("too many arguments");
    return 0;
}
