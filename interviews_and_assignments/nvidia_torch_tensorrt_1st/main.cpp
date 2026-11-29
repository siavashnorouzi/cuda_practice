#include <vector>
#include <iostream>
#include <cmath>
using namespace std;


/*
implement 2D gemm and rms norm kernel fusion using C++ on CPU,
Think about how to optimally compute these two ops together with efficient memory allocation. 

Assuming RMS norm's formula is 

x = [x1, x2, ..., xn]

rms = 0.000001 + sqrt(x1^2 + x2^2 + ... + xn^2) / n

x_rms = x / rms

x_rms = [x1 / rms, x2 / rms, ..., xn / rms]

x_rms_affine = x_rms * affine_weight

*/


void gemm_rms(const std::vector<std::vector<float>>& A,
            	const std::vector<std::vector<float>>& B,
							const std::vector<float>& affine_weight,
							std::vector<vector<float>>& C){
    const int M = A.size();
    const int N = A[0].size();
    const int P = B[0].size();
    
    // A: M x N
    // B: N x P
    // C: M x P
    // RMS will be based on no of cols for each row. each element must be divided by P
    
	for (size_t m = 0; m < M; ++m) {
		float squared_sum = 0.0f;
		for (size_t p = 0; p < P; ++p) {
			float sum = 0.0f;
			for (size_t n = 0; n < N; ++n) {
				sum += A[m][n] * B[n][p];
			}
			C[m][p] = sum;
			squared_sum += sum * sum;
		}

		float rms_norm = std::sqrt(squared_sum / P);
		for (size_t p = 0; p < P; ++p) {
			C[m][p] = (C[m][p] / rms_norm) * affine_weight[p];
		}
	}
}

void gemm_rms_2(const std::vector<std::vector<float>>& A,
            	const std::vector<std::vector<float>>& B,
							const std::vector<float>& affine_weight,
							std::vector<vector<float>>& C){
    const int M = A.size();
    const int N = A[0].size();
    const int P = B[0].size();
    
    // A: M x N
    // B: N x P
    // C: M x P
    // RMS will be based on no of cols for each row. each element must be divided by P
    
    for (int m = 0; m < M; ++m) {
			float sub_sq = 0.0f;
			for (int p = 0; p < P; ++p) {
				float sum = 0.0f;
				for (int n = 0; n < N; ++n) {
					sum += A[m][n] * B[n][p];
				}
				C[m][p] = sum;
				sub_sq += sum * sum;
			}

			float sub_rms = std::sqrt(sub_sq / P);
			for (int p = 0; p < P; ++p) {
				C[m][p] = (C[m][p] / sub_rms) * affine_weight[p];
			}
	}
}

void gemm_rms_3(const std::vector<std::vector<float>>& A,
            	const std::vector<std::vector<float>>& B,
							const std::vector<float>& affine_weight,
							std::vector<vector<float>>& C){
    const int M = A.size();
    const int N = A[0].size();
    const int P = B[0].size();
    
    // A: M x N
    // B: N x P
    // C: M x P
    // RMS will be based on no of cols for each row. each element must be divided by P
    
	for (size_t m = 0; m < M; ++m) {
		for (size_t n = 0; n < N; ++n) {
			for (size_t p = 0; p < P; ++p) {
				C[m][p] += A[m][n] * B[n][p];
			}
		}

		float squared_sum = 0.0f;
		for (size_t p = 0; p < P; ++p) {
			squared_sum += C[m][p] * C[m][p];
		}

		float rms_norm = std::sqrt(squared_sum / P);
		for (size_t p = 0; p < P; ++p) {
			C[m][p] = (C[m][p] / rms_norm) * affine_weight[p];
		}
	}
}

int main(){

    /*
    A: [[1, 2, 3], [4, 5, 6]]
    B: [[1, 2], [3, 4], [5,6]]
    affine_weight: [1.0, 1.0]

    reference: 
    [[0.8737, 1.1120],
    [0.8597, 1.1229]]
    */
    /*
    reference: 
    A1:
    [[2.5, -1.0, 3.7, 0.8], [1.2, 4.3, -2.1, 5.6], [-0.5, 2.9, 1.4, -3.2]]
    B1:
    [[1.5, -2.0, 0.7], [3.2, 1.8, -1.3], [0.9, 2.4, 4.1], [-1.7, 0.6, 2.8]]
    affine_weight1: [1.0, 1.0, 1.0, 1.0]

    [[ 0.2101,  0.2135,  1.7060],
    [ 1.1980,  1.0565,  0.6697],
    [ 1.4212,  0.7148, -0.6850]]
    */

	std::vector<std::vector<float>> A1 = {{2.5, -1.0, 3.7, 0.8},
										  {1.2, 4.3, -2.1, 5.6},
										  {-0.5, 2.9, 1.4, -3.2}};
	std::vector<std::vector<float>> B1 = {{1.5, -2.0, 0.7},
										  {3.2, 1.8, -1.3},
										  {0.9, 2.4, 4.1},
										  {-1.7, 0.6, 2.8}};

	std::vector<float> affine_weight1 = {1.0, 1.0, 1.0, 1.0};

	const size_t M = A1.size();
	const size_t N = A1[0].size();
	const size_t P = B1[0].size();
	std::vector<std::vector<float>> C(M, std::vector<float>(P, 0.0f));

	gemm_rms_3(A1, B1, affine_weight1, C);

	for (size_t m = 0; m < M; ++m) {
		for (size_t p = 0; p < P; ++p) {
			std::cout << C[m][p] << " ";
		}
		std::cout << "\n";
	}
}