#include <cstdlib>
#include <vector>
#include <iostream>

int main() {
    // Define constants.
        const int in_dim = 3;
        const int out_dim = 1;
        const int num_train = 27;
        const int num_test = 3;
        const int num_hidden_layer = 16;

    // Generate training and test data randomly.
        // Initalize vectors.
        std::vector<float> train_data_X(num_train * in_dim);
        std::vector<float> train_data_Y(num_train * out_dim);
        std::vector<float> test_data_X(num_test * in_dim);
        std::vector<float> test_data_Y(num_test * out_dim);
        
        // Define pseudorandom values.
        
        // Use random numbers for x_i values and compute y.
        for (int i = 0; i < (num_train + num_test); i++) {
            float x_1 = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            float x_2 = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            float x_3 = ((float)rand() / RAND_MAX) * 8.0f - 4.0; // [-4, 4]
            
            if (i < num_train) {
                train_data_X[0 + (i * in_dim)] = x_1;
                train_data_X[1 + (i * in_dim)] = x_2;
                train_data_X[2 + (i * in_dim)] = x_3;
                train_data_Y[i] = x_1 + (2 * x_2) + (x_3 * x_3);
            } else {
                test_data_X[0 + (i * in_dim)] = x_1;
                test_data_X[1 + (i * in_dim)] = x_2;
                test_data_X[2 + (i * in_dim)] = x_3;
                test_data_Y[i] = x_1 + (2 * x_2) + (x_3 * x_3);
            }
        }
    
    
    // Define weight and bias values for each of five layers.
        //Layer One - Input
            // Define vectors.
            std::vector<float> weightsOne(in_dim * num_hidden_layer);
            std::vector<float> biasOne(num_hidden_layer, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (in_dim * num_hidden_layer); i++) {
                // Fill weights.
                weightsOne[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (num_hidden_layer); i++) {
                // Fill bias values.
                biasOne[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }
        
        //Layer Two - Internal Layer
            // Define vectors.
            std::vector<float> weightsTwo(num_hidden_layer * num_hidden_layer);
            std::vector<float> biasTwo(num_hidden_layer, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (num_hidden_layer * num_hidden_layer); i++) {
                // Fill weights.
                weightsTwo[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (num_hidden_layer); i++) {
                // Fill bias values.
                biasTwo[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }


        //Layer Three - Output
            // Define vectors.
            std::vector<float> weightsThree(out_dim * num_hidden_layer);
            std::vector<float> biasThree(out_dim, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (out_dim * num_hidden_layer); i++) {
                // Fill weights.
                weightsThree[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (out_dim); i++) {
                // Fill bias values.
                biasThree[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }
        

    // // Print test data.
    //     // Print weights.
    //         // Print weight layer one.
    //         std::cout << "\n Weight Layer One:";
    //         for (int i = 0; i < (in_dim * num_hidden_layer); i++) {
    //             // Fill weights.
    //             std::cout << " " << weightsOne[i];
    //         }

    //         // Print weight layer two.
    //         std::cout << "\n Weight Layer Two:";
    //         for (int i = 0; i < (num_hidden_layer * num_hidden_layer); i++) {
    //             // Fill weights.
    //             std::cout << " " << weightsTwo[i];
    //         }

    //         // Print weight layer three.
    //         std::cout << "\n Weight Layer Three:";
    //         for (int i = 0; i < (out_dim * num_hidden_layer); i++) {
    //             // Fill weights.
    //             std::cout << " " << weightsThree[i];
    //         }

    //     // Print bias values.
    //     for (int i = 0; i < out_dim; i++) {
    //         // Fill bias values.
    //         std::cout << "\n \t Bias 1: " << biasOne[i];
    //         std::cout << "\n \t Bias 2: " << biasTwo[i];
    //         std::cout << "\n \t Bias 3: " << biasThree[i];
    //     }
}
