#include "neural_network.h"
#include <fstream>
#include <iostream>
#include <ostream>
#include <sstream>
#include <stdexcept>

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

    DenseLayer layer(inputSize, outputSize, "leakyrelu");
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

void NeuralNetwork::importNetwork(std::string filename, const Matrix &input,
                                  const Matrix &target) {
  importNetworkData(filename, input, target);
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
  exportNetworkData(filename);
  for (size_t i = 0; i < hiddenLayers.size(); i++) {
    hiddenLayers[i].exportWeights("w" + std::to_string(i), filename);
  }
  output.exportWeights("w" + std::to_string(hiddenLayers.size()), filename);

  for (size_t i = 0; i < hiddenLayers.size(); i++) {
    hiddenLayers[i].exportBiases("b" + std::to_string(i), filename);
  }
  output.exportBiases("b" + std::to_string(hiddenLayers.size()), filename);
}

void NeuralNetwork::exportNetworkData(std::string filename) {
  std::ofstream(filename, std::ios::trunc).close();
  std::ofstream file(filename, std::ios::app);

  if (!file.is_open())
    throw std::invalid_argument("Could not open file");
  for (size_t i = 0; i < topology.size(); i++) {
    file << std::to_string(topology[i]) << " ";
  }
  file << "\n"
       << std::to_string(neurons) << "\n"
       << std::to_string(layers) << "\n"
       << std::to_string(learningRate) << "\n";
}

void NeuralNetwork::importNetworkData(std::string filename, const Matrix &input,
                                      const Matrix &target) {
  std::ifstream file(filename);

  std::vector<int> topology;

  if (!file.is_open())
    throw std::invalid_argument("Filename does not exist or failed to open!");

  std::string result;

  std::getline(file, result);
  std::stringstream ss(result);
  std::string data;
  while (ss >> data) {
    topology.emplace_back(std::stoi(data));
  }
  int neurons = 0, layers = 0;
  double learningRate;

  for (int i = 0; i < 3; i++) {
    std::getline(file, result);

    ss >> result;
    switch (i) {
    case 0:
      neurons = std::stoi(result);
      break;
    case 1:
      layers = std::stoi(result);
      break;
    case 2:
      learningRate = std::stod(result);
      break;
    }
  }

  if (neurons != this->neurons)
    std::cout << "Neurons updated to " << neurons << std::endl;
  if (layers != this->layers)
    std::cout << "Layers updated to " << layers << std::endl;
  if (learningRate != this->learningRate)
    std::cout << "Learning rate updated to " << learningRate << std::endl;

  if (!topology.empty()) {
    NeuralNetwork resultNetwork(topology, learningRate, input, target);
    *this = resultNetwork;
  } else {
    NeuralNetwork resultNetwork(layers, neurons, learningRate, input, target);
    *this = resultNetwork;
  }
}
