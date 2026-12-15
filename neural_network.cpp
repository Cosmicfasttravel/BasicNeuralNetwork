#include "neural_network.h"
#include <fstream>
#include <iostream>
#include <ostream>

NeuralNetwork::NeuralNetwork(const int layers, const int neurons,
                             const double learningRate, const Matrix &input,
                             const Matrix &target)
    : neurons(neurons), layers(layers), learningRate(learningRate),
      output(neurons, target.getCols(), "sigmoid"), input(input),
      target(target) {
  for (int i = 0; i < layers; i++) {
    int inputSize = input.getCols();
    if (i != 0)
      inputSize = neurons;

    DenseLayer layer(inputSize, neurons, "relu");
    hiddenLayers.emplace_back(layer);
  }
}

NeuralNetwork::NeuralNetwork(const std::vector<int> &topology,
                             const double learningRate, const Matrix &input,
                             const Matrix &target)
    : topology(topology), learningRate(learningRate),
      output(topology.empty() ? input.getCols() : topology.back(),
             target.getCols(), "sigmoid"),
      input(input), target(target) {
  for (size_t i = 0; i < topology.size(); i++) {
    int inputSize = input.getCols();
    if (i != 0)
      inputSize = topology[i - 1];
    int outputSize = topology[i];

    DenseLayer layer(inputSize, outputSize, "relu");
    hiddenLayers.emplace_back(layer);
  }
  layers = topology.size();
}

void NeuralNetwork::train(const int epochs) {
  int step = std::max(1, epochs / 100);

  for (int i = 0; i < epochs; i++) {
    if ((i + 1) % step == 0 || (i + 1) % step == epochs) {
      int percent = ((i + 1) * 100 / epochs);
      std::cout << "\rTraining: " << percent << "%" << std::flush;
    }

    std::vector<Matrix> hiddenOutputs;
    hiddenOutputs.emplace_back(input);

    for (unsigned int j = 0; j < hiddenLayers.size(); j++) {
      Matrix hiddenOutput = hiddenLayers[j].forward(hiddenOutputs[j]);
      hiddenOutputs.emplace_back(hiddenOutput);
    }
    Matrix predictions =
        output.forward(hiddenOutputs[hiddenOutputs.size() - 1]);

    Matrix loss = predictions.mseDerivative(target);
    Matrix outputGradient = output.backward(loss, learningRate);

    std::vector<Matrix> hiddenGradients;
    hiddenGradients.emplace_back(outputGradient);

    for (int j = 0; j < layers; j++) {
      Matrix hiddenGradient =
          hiddenLayers[hiddenLayers.size() - 1 - j].backward(hiddenGradients[j],
                                                             learningRate);
      hiddenGradients.emplace_back(hiddenGradient);
    }
  }
  std::cout << std::endl;
}

Matrix NeuralNetwork::inference() {
  std::vector<Matrix> finalOutputs;
  finalOutputs.emplace_back(input);

  for (unsigned int i = 0; i < hiddenLayers.size(); i++) {
    Matrix finalOutput = hiddenLayers[i].forward(finalOutputs[i]);
    finalOutputs.emplace_back(finalOutput);
  }
  Matrix finalPrediction =
      output.forward(finalOutputs[finalOutputs.size() - 1]);
  return finalPrediction;
}

void NeuralNetwork::importNetwork(std::string filename) {
  for (size_t i = 0; i < hiddenLayers.size(); i++) {
    hiddenLayers[i].loadWeights("w" + std::to_string(i), filename);
  }
  output.loadWeights("w" + std::to_string(hiddenLayers.size()), filename);

  for (size_t i = 0; i < hiddenLayers.size(); i++) {
    hiddenLayers[i].loadBiases("b" + std::to_string(i), filename);
  }
  output.loadBiases("b" + std::to_string(hiddenLayers.size()), filename);
}

void NeuralNetwork::exportNetwork(std::string filename) {
  std::ofstream(filename, std::ios::trunc).close();
  for (size_t i = 0; i < hiddenLayers.size(); i++) {
    hiddenLayers[i].exportWeights("w" + std::to_string(i), filename);
  }
  output.exportWeights("w" + std::to_string(hiddenLayers.size()), filename);

  for (size_t i = 0; i < hiddenLayers.size(); i++) {
    hiddenLayers[i].exportBiases("b" + std::to_string(i), filename);
  }
  output.exportBiases("b" + std::to_string(hiddenLayers.size()), filename);
}
