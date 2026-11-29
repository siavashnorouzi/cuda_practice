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


/*

[ 1 2 3].    [1,2].  -> [22 27] -> 
[ 4 5 6]     [3 4]      [49 64]    
             [5 6]


for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            float sum_squared = 0.0f;
            float mul_result = 0.0f;
            for (int p = 0; p < P; ++p) {
                mul_result += A[m][n] * B[n][p];
                sum_squared = mul_result * mul_result;
                float rms = sum_squared;
                //C[m][p] = affine_weight[p] * std::sqrt(sum_squared) / P;
            }
            //C[m][n] = acc
        }
    }
    */

void gemm_rms(vector<vector<float>>& A, vector<vector<float>>& B, vector<float>& affine_weight, vector<vector<float>>& C){
    const int M = A.size();
    const int N = A[0].size();
    const int P = B[0].size();
    
    // A: M x N
    // B: N x P
    // C: M x P
    // RMS will be based on no of cols for each row. each element must be divided by P
    
    int p_col = 0;
    
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            float squared_el = 0.0f;
            for (int p = 0; p < P; ++p) {
                acc += A[m][n] * B[n][p];
                C[m][p] = acc;
            }
            squared_el = C[m][p_col];
            squared_el = squared_el * squared_el;
            C[m][p_col] = std::sqrt(C[m][p_col]) / squared_el;
            p_col = p_col + 1;
        }
        p_col = 0;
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

}