#include <cstdlib>
#include <vector>
#include <iostream>


// =
#define checkCall(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "Error: \n" << cudaGetErrorString(error); \
            exit(EXIT_FAILURE); \
        } \
    } while (0) \


int main() {
    // Define constants.
        const int in_dim = 3;
        const int out_dim = 1;
        const int num_train = 27;
        const int num_test = 3;
        const int num_data = num_train + num_test;
        const int num_hidden_layer = 16;

    // Generate training and test data randomly.
        // Initalize vectors.
        std::vector<float> train_data_X(num_train * in_dim);
        std::vector<float> train_data_Y(num_train * out_dim);
        std::vector<float> test_data_X(num_test * in_dim);
        std::vector<float> test_data_Y(num_test * out_dim);
        
        // Use random numbers for x_i values and compute y.
        for (int i = 0; i < (num_train + num_test); ++i) {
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
            for (int i = 0; i < (in_dim * num_hidden_layer); ++i) {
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
            for (int i = 0; i < (num_hidden_layer * num_hidden_layer); ++i) {
                // Fill weights.
                weightsTwo[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (num_hidden_layer); ++i) {
                // Fill bias values.
                biasTwo[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }


        //Layer Three - Output
            // Define vectors.
            std::vector<float> weightsThree(out_dim * num_hidden_layer);
            std::vector<float> biasThree(out_dim, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (out_dim * num_hidden_layer); ++i) {
                // Fill weights.
                weightsThree[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (out_dim); ++i) {
                // Fill bias values.
                biasThree[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }
        

        // Port actions to the GPU.
            // Initialize unique variables.
            float *device_X, *device_Y;
            float *device_weights_1, *device_biases_1;
            float *device_weights_2, *device_biases_2;
            float *device_weights_3, *device_biases_3;
            float *device_nodes_1, *device_nodes_2, *device_nodes_3; // Nodes only exist on the GPU.
        
            // // // Allocate device (GPU) memory.
            checkCall(cudaMalloc(&device_X, num_train * in_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_Y, num_train * out_dim * sizeof(float)));

            checkCall(cudaMalloc(&device_weights_1, in_dim * num_hidden_layer * sizeof(float)));
            checkCall(cudaMalloc(&device_biases_1, num_hidden_layer * sizeof(float)));
            checkCall(cudaMalloc(&device_nodes_1, num_train * num_hidden_layer * sizeof(float)));
            
            checkCall(cudaMalloc(&device_weights_2, num_hidden_layer * num_hidden_layer * sizeof(float)));
            checkCall(cudaMalloc(&device_biases_2, num_hidden_layer * sizeof(float)));
            checkCall(cudaMalloc(&device_nodes_2, num_train * num_hidden_layer * sizeof(float)));
            
            checkCall(cudaMalloc(&device_weights_3, out_dim * num_hidden_layer * sizeof(float)));
            checkCall(cudaMalloc(&device_biases_3, out_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_nodes_3, out_dim * num_hidden_layer * sizeof(float)));
            
            cudaDeviceSynchronize();

            // Copy local data to device. - Nodes not included.
            checkCall(cudaMemcpy(device_X, train_data_X.data(), train_data_X.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_Y, train_data_Y.data(), train_data_Y.size() * sizeof(float), cudaMemcpyHostToDevice));

            checkCall(cudaMemcpy(device_weights_1, weightsOne.data(), weightsOne.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_biases_1, biasOne.data(), biasOne.size() * sizeof(float), cudaMemcpyHostToDevice));

            checkCall(cudaMemcpy(device_weights_2, weightsTwo.data(), weightsTwo.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_biases_2, biasTwo.data(), biasTwo.size() * sizeof(float), cudaMemcpyHostToDevice));

            checkCall(cudaMemcpy(device_weights_3, weightsThree.data(), weightsThree.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_biases_3, biasThree.data(), biasThree.size() * sizeof(float), cudaMemcpyHostToDevice));
            
            cudaDeviceSynchronize();
            
            // Pull device data to local memory.
            std::vector<float> loc(out_dim * num_hidden_layer);
            checkCall(cudaMemcpy(loc.data(), device_weights_1, weightsOne.size() * sizeof(float), cudaMemcpyDeviceToHost));
            cudaDeviceSynchronize();

            // Free GPU memory.
            cudaFree(device_X);
            cudaFree(device_Y);
            cudaFree(device_weights_1);
            cudaFree(device_biases_1);
            cudaFree(device_weights_2);
            cudaFree(device_biases_2);
            cudaFree(device_weights_3);
            cudaFree(device_biases_3);
            cudaFree(device_nodes_1);
            cudaFree(device_nodes_2);
            cudaFree(device_nodes_3);
        
        // Print loc values to verify complete action.
        std::cout << "Test:";
        for (int i = 0; i < loc.size(); ++i) {
            // Fill bias values.
            std::cout << "\n" << (i + 1) << ".\t" << loc[i];
        }
}