#include "solver.hpp"
#include <iostream>
#include <random>

bool RandomStressTest() {
	std::mt19937 rng(42);

	for (int iter = 0; iter < 10000; ++iter) {
		int n = rng() % 50 + 1;
		int max = rng() % 20;

		CandyData data;
		data.homes = n;
		data.max = max;
		data.pieces.resize(n);

		for (int i = 0; i < n; ++i) {
			data.pieces[i] = rng() % 10;
		}

		auto result = SolveCandies(data);

		// Brute-force reference
		int best_sum = -1;
		int best_l = 0, best_r = 0;

		for (int i = 0; i < n; ++i) {
			int s = 0;
			for (int j = i; j < n; ++j) {
				s += data.pieces[j];
				if (s <= max &&
					(s > best_sum ||
					(s == best_sum && i < best_l))) {
					best_sum = s;
					best_l = i;
					best_r = j;
				}
			}
		}

		if (best_sum == -1) {
			if (result != std::nullopt) {
				std::cerr << "Mismatch: expected no solution\n";
				return false;
			}
		} else {
			if ((result == std::nullopt) ||
				result.value().start != best_l + 1 ||
				result.value().end != best_r + 1 ||
				result.value().sum != best_sum) {
				std::cerr << "Mismatch found\n";
				return false;
			}
		}
	}

	return true;
}

int main() {
	const bool result = RandomStressTest();

	std::cout << (result
			? "Property-based Test Pass!\n"
			: "Property-based Test Fail!\n");

	return result? 0 : 1;
}
