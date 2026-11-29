#include "solver.hpp"

std::optional<Solution> SolveCandies(const CandyData& data) {
	const int num_of_homes = data.homes;
	const int max_candies = data.max;
	
	int left = 0, right = 0;
	int best_left = 0, best_right = 0;
	int sum = 0, best_sum = -1;

	const std::vector<int>& pieces = data.pieces;

	while (right < num_of_homes) {
		sum += pieces[right];

		if (pieces[right] > max_candies) {
			sum = 0;
			left = right + 1;
			right++;
			continue;
		}

		while(sum > max_candies) {
			sum -= pieces[left];
			left++;
		}

		if (sum > best_sum) {
			best_left = left;
			best_right = right;
			best_sum = sum;
		}
		
		// To serve the requirement:
		// If there is more than one such sequence of homes, 
		// select the one with the lowest numbered first
		// home.
		if (sum == best_sum) {
			if (left < best_left) {
				best_left = left;
				best_right = right;
			}
		}

		right++;
	}
	
	if (best_sum == -1) {
		return std::nullopt;
	}
	
	return Solution {best_left + 1,
		best_right + 1,
		best_sum};
}