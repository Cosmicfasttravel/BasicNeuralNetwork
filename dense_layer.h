#ifndef DENSE
#define DENSE
#include "matrix.h"

class Dense{
    public:
        Dense(size_t input_size, size_t output_size);

        Matrix forward(const Matrix& input);
        Matrix backward(const Matrix& output_gradient, double learning_rate);

}


#endif //DENSE
