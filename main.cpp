#include "matrix.h"
#include <iostream>
#include "dense_layer.h"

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

    DenseLayer hidden(input.getCols(), neurons, "relu");
    DenseLayer output(neurons, 1, "sigmoid");

    double lr = 0.1;

    for(int i = 0; i < 100000; i++){
        Matrix outputHidden = hidden.forward(input);
        Matrix predictions = output.forward(outputHidden);

        Matrix dLoss = predictions.mseDerivative(target);

        Matrix dHidden = output.backward(dLoss, lr);
        hidden.backward(dHidden, lr);

        std::cout << "Epoch: " << i << ", Loss: " << predictions.mse(target).mean() << "\n";
    }
    Matrix finalHidden = hidden.forward(input);
    Matrix finalPrediction = output.forward(finalHidden);
    finalPrediction.print();
}
