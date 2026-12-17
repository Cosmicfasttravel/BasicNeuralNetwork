#ifndef NEURAL
#define NEURAL
#include "dense_layer.h"
#include "matrix.h"

class NeuralNetwork {
public:
  NeuralNetwork(const int layers, const int neurons, const double learningRate,
                const Matrix &input, const Matrix &target);

  NeuralNetwork(const std::vector<int> &topology, const double learningRate,
                const Matrix &input, const Matrix &target);

  void train(const int epochs);
  Matrix inference();

  void importNetwork(std::string filename, const Matrix &input,
                     const Matrix &target);
  void exportNetwork(std::string filename);

  void exportNetworkData(std::string filename);
  void importNetworkData(std::string filename, const Matrix &input,
                         const Matrix &target);

private:
  std::vector<int> topology;

  int neurons = 0, layers = 0;
  double learningRate;

  DenseLayer output;

  Matrix input;
  Matrix target;

  std::vector<DenseLayer> hiddenLayers;
};

#endif // NEURAL
