#include <vector>
#include <iostream>

int main() {
    // Input and output dimensions
        const int in_dim = 3;

    // Input local data
        std::vector<float> in_data = {1.0f, 1.0f, 1.0f};
    
    // Print input data
        std::cout << "Input Data:";
        for (int i = 0; i < in_dim; ++i) {
            std::cout << " " << in_data[i];
        }
}