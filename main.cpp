#include "matrix.h"
#include <iostream>
#include "dense_layer.h"
#include <fstream>

int main(){
    
    Matrix input(4, 2);
    input(0, 0) = 0; input(0, 1) = 0;
    input(1, 0) = 0; input(1, 1) = 1;
    input(2, 0) = 1; input(2, 1) = 0;
    input(3, 0) = 1; input(3, 1) = 1;

    Matrix target(4, 1);
    target(0, 0) = 0;
    target(1, 0) = 1;
    target(2, 0) = 1;
    target(3, 0) = 0;

    int neurons = 32;
    int layers = 2;

    std::vector<DenseLayer> hiddenLayers;
    for(int i = 0; i < layers; i++){
        int inputSize = input.getCols();
        if(i != 0) inputSize = neurons;

        DenseLayer layer(inputSize, neurons, "relu");
        hiddenLayers.emplace_back(layer);
    }

    DenseLayer output(neurons, 1, "sigmoid");

    double lr = 0.01;

    int epochs = 1000000;
    for(int i = 0; i < epochs; i++){
        std::vector<Matrix> hiddenOutputs;
        hiddenOutputs.emplace_back(input);
        for(unsigned int j = 0; j < hiddenLayers.size(); j++){
            Matrix hiddenOutput = hiddenLayers[j].forward(hiddenOutputs[j]);
            hiddenOutputs.emplace_back(hiddenOutput);
        }
        Matrix predictions = output.forward(hiddenOutputs[hiddenOutputs.size() - 1]);

        Matrix dLoss = predictions.mseDerivative(target);
        Matrix outputGradient = output.backward(dLoss, lr);

        std::vector<Matrix> hiddenGradients;
        hiddenGradients.emplace_back(outputGradient);
        for(int j = 0; j < layers; j++){
            Matrix hiddenGradient = hiddenLayers[hiddenLayers.size() - 1 - j].backward(hiddenGradients[j], lr);
            hiddenGradients.emplace_back(hiddenGradient);
        }

    }

    std::vector<Matrix> finalOutputs;
    finalOutputs.emplace_back(input);
    for(unsigned int j = 0; j < hiddenLayers.size(); j++){
        Matrix finalOutput = hiddenLayers[j].forward(finalOutputs[j]);
        finalOutputs.emplace_back(finalOutput);
    }
    Matrix finalPrediction = output.forward(finalOutputs[finalOutputs.size() - 1]);

    finalPrediction.print();
}
