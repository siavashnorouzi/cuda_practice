#include <iostream>

// First question was fibonacci both recursive and iterative

// Second questions was how to calculate the following:
// int power(base, exponent)
// My approach was iterative and then bit shifting which only works for powers of 2
// They were probably looking for something like:

double pow(double x, int n) {
	if (n == 0) return 1;
	if (n < 0) return 1 / pow(x, -n);
	double half = pow(x, n / 2);
	if (n % 2 == 0) return half * half;
	return half * half * x;
}


// Third question was memcpy

void myMemcpy(void* dst, const void* src, size_t count) {
  // null checking and other guards
	
	for (size_t i = 0; i < count; ++i) {
		//dst[i] = src[i];
		*((char*)dst + i) = *((char*)src + i);	// Very close to what I did which was correct (with his help)
	}
}