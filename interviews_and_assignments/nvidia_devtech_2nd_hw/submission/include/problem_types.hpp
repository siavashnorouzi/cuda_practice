#pragma once
#include <vector>

struct CandyData {
	int homes;
	int max;
	std::vector<int> pieces;
};

struct Solution {
	int start;
	int end;
	int sum;

	bool operator==(const Solution& other) const {
		return ((start == other.start)
						&& (end == other.end)
						&& (sum == other.sum));
	}

	bool operator!=(const Solution& other) const {
		return !(*this == other);
	}
};