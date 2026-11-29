# Trick or Treat – Sliding Window Solution

This project solves a constrained subarray problem: given a list of homes with candy counts and a maximum candy limit, it finds a contiguous sequence of homes whose total candy count is **as large as possible without exceeding the limit**.
If multiple sequences achieve the same maximum sum, the one with the **lowest starting home index** is selected.

The solution uses an **O(N) sliding window (two-pointer)** algorithm, which is optimal for this problem.

---

## Project Structure

```
.
├── include/
│   ├── problem_types.hpp    # Data structures shared across modules
│   ├── input_parser.hpp     # ASCII input parser interface
│   └── solver.hpp           # Core algorithm interface
├── src/
│   ├── input_parser.cpp     # Input parsing implementation
│   └── solver.cpp           # Sliding window solver implementation
├── main.cpp                 # Program entry point
├── CMakeLists.txt
└── input.txt                # Example input file
```

---

## Input Format

The input file is plain ASCII text with the following format:

```
<number_of_homes>
<max_candies>
<candies_at_home_1>
<candies_at_home_2>
...
<candies_at_home_N>
```

Example:
```
5
10
2
4
3
2
1
```

---

## Build Instructions

This project uses **CMake** and requires a C++17-compatible compiler.

```bash
mkdir build
cd build
cmake ..
make
```

---

## Run Instructions

From the `build` directory:

```bash
./trick_or_treat ../input.txt
```

### Output

- If a valid sequence exists:
  ```
  Start at home X and go to home Y getting Z pieces of candy
  ```
- If no valid sequence exists:
  ```
  Don't go there
  ```

---

## Notes

- The algorithm runs in linear time and constant extra space.
- Parallelization (CPU or GPU) is intentionally avoided, as the sliding window has inherent loop-carried dependencies.

## Testing (Optional)

Table-driven and property-based tests are provided under the `tests/` directory.
They can be built by enabling the `ENABLE_TESTS` CMake option:

```bash
cmake -DENABLE_TESTS=ON ..
make
```