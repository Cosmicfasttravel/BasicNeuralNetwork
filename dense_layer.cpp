#include "dense_layer.h"
#include <cmath>
DenseLayer::DenseLayer(size_t inputSize, size_t outputSize, std::string activationType) : weights(inputSize, outputSize), biases(1, outputSize),
    lastInput(1, 1), lastZ(1, 1), activation(activationType)
    {
        double limit = std::sqrt(1.0 / inputSize);
        weights.randomize(-limit, limit);
        biases.randomize(0.01, 0.1);
    }
    

Matrix DenseLayer::forward(const Matrix& input){
    lastInput = input;

    lastZ = input.multiply(weights).broadcastAdd(biases);

    if(activation == "relu") lastZ = lastZ.relu();
    else if(activation == "sigmoid") lastZ = lastZ.sigmoid();

    return lastZ;
}

Matrix DenseLayer::backward(const Matrix& outputGradient, double learningRate){
    Matrix dz(outputGradient.getRows(), outputGradient.getCols());
    if(activation == "relu") dz = outputGradient.elementMultiply(lastZ.reluDerivative());
    else if (activation == "sigmoid") dz = outputGradient.elementMultiply(lastZ.sigmoidDerivative());
    else dz = outputGradient;

    double batchSize = static_cast<double>(lastInput.getRows());
    Matrix dw = lastInput.transpose().multiply(dz) * (1.0 / batchSize);
    Matrix db = dz.sumRows() * (1.0 / batchSize);

    Matrix dInput = dz.multiply(weights.transpose());

    weights = weights - (dw * learningRate);
    biases = biases - (db * learningRate);

    return dInput;
}

void DenseLayer::set(const Matrix& weights, const Matrix& biases){
    this->weights = weights;
    this->biases = biases;
}
