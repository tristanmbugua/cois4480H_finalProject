#include <cstdlib>
#include <vector>
#include <iostream>


#define checkCall(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "Error: \n" << cudaGetErrorString(error); \
            exit(EXIT_FAILURE); \
        } \
    } while (0) \

__global__ void forwardPass(const float* in, const float* weights, const float* biases, float* nodes,
                              int size, int num_inputs, int num_outputs) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && column < num_outputs) {
        float sum = biases[column];
        for (int i = 0; i < num_inputs; ++i) {
            sum += in[row * num_inputs + i] * weights[i * num_outputs + column];
        }
        nodes[row * num_outputs + column] = sum;
    }
}

__global__ void forward_sigmoid(const float* nodes, float* activations, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        // activations[index] = fmaxf(0.0f, nodes[index]);
        activations[index] = (1.0f) / (1.0f + expf(-nodes[index]));
    }
}


int main() {
    // Define constants.
        const int in_dim = 3;
        const int out_dim = 1;
        const int hidden_dim = 16;

        // Adjust number of training instances to better map to the grid I'm making.
        const int num_train = 128;
        const int num_test = 16;
        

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
            std::vector<float> weightsOne(in_dim * hidden_dim);
            std::vector<float> biasOne(hidden_dim, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (in_dim * hidden_dim); ++i) {
                // Fill weights.
                weightsOne[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (hidden_dim); i++) {
                // Fill bias values.
                biasOne[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }
        
        //Layer Two - Internal Layer
            // Define vectors.
            std::vector<float> weightsTwo(hidden_dim * hidden_dim);
            std::vector<float> biasTwo(hidden_dim, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (hidden_dim * hidden_dim); ++i) {
                // Fill weights.
                weightsTwo[i] = ((float)rand() / RAND_MAX) * 4.0f - 2.0; // [-2, 2]
            }
            for (int i = 0; i < (hidden_dim); ++i) {
                // Fill bias values.
                biasTwo[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0; // [-1, 1]
            }


        //Layer Three - Output
            // Define vectors.
            std::vector<float> weightsThree(out_dim * hidden_dim);
            std::vector<float> biasThree(out_dim, 0.0f);
            
            //Fill vectors.
            for (int i = 0; i < (out_dim * hidden_dim); ++i) {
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
            float *device_weights_1, *device_biases_1, *device_activations_1;
            float *device_weights_2, *device_biases_2, *device_activations_2;
            float *device_weights_3, *device_biases_3, *device_activations_3;
            float *device_nodes_1, *device_nodes_2, *device_nodes_3; // Nodes only exist on the GPU.
        
            // // // Allocate device (GPU) memory.
            checkCall(cudaMalloc(&device_X, num_train * in_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_Y, num_train * out_dim * sizeof(float)));

            checkCall(cudaMalloc(&device_weights_1, in_dim * hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_biases_1, hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_nodes_1, num_train * hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_activations_1, num_train * hidden_dim * sizeof(float)));

            checkCall(cudaMalloc(&device_weights_2, hidden_dim * hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_biases_2, hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_nodes_2, num_train * hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_activations_2, num_train * hidden_dim * sizeof(float)));
            
            checkCall(cudaMalloc(&device_weights_3, out_dim * hidden_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_biases_3, out_dim * sizeof(float)));
            checkCall(cudaMalloc(&device_nodes_3, out_dim * hidden_dim * sizeof(float)));
            
            cudaDeviceSynchronize();

            // Copy local data to device. - Nodes and activations not included.
            checkCall(cudaMemcpy(device_X, train_data_X.data(), train_data_X.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_Y, train_data_Y.data(), train_data_Y.size() * sizeof(float), cudaMemcpyHostToDevice));

            checkCall(cudaMemcpy(device_weights_1, weightsOne.data(), weightsOne.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_biases_1, biasOne.data(), biasOne.size() * sizeof(float), cudaMemcpyHostToDevice));

            checkCall(cudaMemcpy(device_weights_2, weightsTwo.data(), weightsTwo.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_biases_2, biasTwo.data(), biasTwo.size() * sizeof(float), cudaMemcpyHostToDevice));

            checkCall(cudaMemcpy(device_weights_3, weightsThree.data(), weightsThree.size() * sizeof(float), cudaMemcpyHostToDevice));
            checkCall(cudaMemcpy(device_biases_3, biasThree.data(), biasThree.size() * sizeof(float), cudaMemcpyHostToDevice));
            
            cudaDeviceSynchronize();
            
            // Design grid and blocks for parallelization.
            // We will use this structure to implement data 
            // modification during training.
            dim3 block2D(8, 8);
            dim3 grid_nodes_1(((hidden_dim + 7) / (8)), ((num_train + 7) / (8)));
            dim3 grid_weights_1(((hidden_dim + 7) / (8)), ((in_dim + 7) / (8)));
            dim3 grid_nodes_2(((hidden_dim + 7) / (8)), ((num_train + 7) / (8)));
            dim3 grid_weights_2(((hidden_dim + 7) / (8)), ((in_dim + 7) / (8)));

            int num_threads = 64;
            int hidden_blocks = (num_train * hidden_dim + num_threads - 1) / num_threads;

            forwardPass<<<grid_nodes_1, block2D>>>(device_X, device_weights_1, device_biases_1, device_nodes_1, num_train, in_dim, hidden_dim);
            forward_sigmoid<<<hidden_blocks, num_threads>>>(device_nodes_1, device_activations_1, num_train);
            
            forwardPass<<<grid_nodes_2, block2D>>>(device_activations_1, device_weights_2, device_biases_2, device_nodes_2, num_train, hidden_dim, hidden_dim);
            forward_sigmoid<<<hidden_blocks, num_threads>>>(device_nodes_2, device_activations_2, num_train);
            
            forwardPass<<<grid_nodes_2, block2D>>>(device_activations_2, device_weights_3, device_biases_3, device_nodes_3, num_train, hidden_dim, out_dim);
            
            //Pull activation data to verify data flow.
            std::vector<float> loc(num_train);
            checkCall(cudaMemcpy(loc.data(), device_activations_2, num_train * sizeof(float), cudaMemcpyDeviceToHost));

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
        
        // Print Loc Values
        std::cout << "Test:";
        for (int i = 0; i < loc.size(); ++i) {
            std::cout << "\n" << (i + 1) << ".\t" << loc[i];
        }
}