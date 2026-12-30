#include <stdio.h>

static int sum(const int *values, int count) {
    int total = 0;
    for (int i = 0; i < count; ++i) {
        total += values[i];
    }
    return total;
}

int main(void) {
    const int values[] = {6, 12, 24};
    printf("%d\n", sum(values, 3));
    return 0;
}
