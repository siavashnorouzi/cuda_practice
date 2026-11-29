#include "solver.hpp"
#include <iostream>
#include <optional>

bool RunTests() {
	struct TestCase {
		CandyData input;
		std::optional<Solution> expected;
	};

	std::vector<TestCase> tests = {
		{ {5, 10, {2,4,3,2,1}}, Solution {2,5,10} },
		{ {2, 3, {5,6}}, std::nullopt },
		{ {5, 3, {1,1,1,1,10}}, Solution {1,3,3} },
		{ {1, 0, {0}}, Solution {1,1,0} },
		{ {3, 10, {10,0,0}}, Solution {1,1,10} },
	};

	for (size_t i = 0; i < tests.size(); ++i) {
		auto result = SolveCandies(tests[i].input);
		if (result != tests[i].expected) {
			std::cerr << "Test " << i << " failed\n";
			return false;
		}
	}

	return true;
}

int main() {
	const bool result = RunTests();

	std::cout << (result
			? "Table-driven Test Pass!\n"
			: "Table-driven Test Fail!\n");

	return result? 0 : 1;
}
