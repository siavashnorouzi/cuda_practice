#include "input_parser.hpp"
#include <fstream>
#include <stdexcept>

CandyData ParseInputFile(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open input file");
  }

  CandyData input{};

  if (!(in >> input.homes >> input.max)) {
    throw std::runtime_error("Invalid input header");
  }

  if (input.homes <= 0 || input.homes > 10000) {
    throw std::runtime_error("Number of homes must be between 1 and 10,000");
  }

  if (input.max < 0 || input.max > 1000) {
    throw std::runtime_error("Max pieces of candies must be between 0 and 1000");
  }

  input.pieces.resize(input.homes);
  for (int i = 0; i < input.homes; ++i) {
    if (!(in >> input.pieces[i])) {
      throw std::runtime_error("Invalid home count");
    }

    if (input.pieces[i] < 0 || input.pieces[i] > 1000) {
      throw std::runtime_error("Candy pieces at each home must be between 0 and 1000");
    }
  }

  return input;
}

