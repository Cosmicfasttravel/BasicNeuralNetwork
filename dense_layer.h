#ifndef DENSE
#define DENSE
#include "matrix.h"
#include <string>

class DenseLayer{
    public:
        DenseLayer(size_t inputSize, size_t outputSize, std::string activationType);

        Matrix forward(const Matrix& input);
        Matrix backward(const Matrix& outputGradient, double learningRate);

        void set(const Matrix& weights, const Matrix& biases);
    private:
        Matrix weights;
        Matrix biases;
        
        Matrix lastInput;
        Matrix lastZ;

        std::string activation;
};


#endif //DENSE
