#ifndef DENSE
#define DENSE
#include "matrix.h"

class Dense{
    public:
        Dense(size_t inputSize, size_t outputSize);

        Matrix forward(const Matrix& input);
        Matrix backward(const Matrix& outputGradient, double learningRate)           

}


#endif //DENSE
