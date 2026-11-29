
#include "input_parser.hpp"
#include "problem_types.hpp"
#include "solver.hpp"
#include <iostream>
#include <vector>

void CheckResult(const std::optional<Solution>& result) {
	if (result == std::nullopt) {
		std::cout << "Don't go there\n";
	} else {
		Solution solution = result.value();
		std::cout << "Start at home " << solution.start
							<< " and go to home " << solution.end
							<< " getting " << solution.sum << " pieces of candy\n";
	}
}

int main(int argc, char** argv) {
	try {
		if (argc != 2) {
			std::cerr << "Usage: " << argv[0] << " input.txt\n";
			return 1;
		}

		CandyData candy_data = ParseInputFile(std::string(argv[1]));

		std::optional<Solution> result = SolveCandies(candy_data);

		CheckResult(result);
	
	} catch (const std::exception& e) {
		std::cerr << "Error: " << e.what() << "\n";
		return 1;
	}
	

	return 0;
}
