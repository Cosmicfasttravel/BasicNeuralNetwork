#include "matrix.h"
#include "neural_network.h"
#include <iostream>

int main() {

  Matrix input(4, 2);
  input(0, 0) = 0;
  input(0, 1) = 0;
  input(1, 0) = 0;
  input(1, 1) = 1;
  input(2, 0) = 1;
  input(2, 1) = 0;
  input(3, 0) = 1;
  input(3, 1) = 1;

  Matrix target(4, 1);
  target(0, 0) = 1;
  target(1, 0) = 0;
  target(2, 0) = 0;
  target(3, 0) = 1;

  std::vector<int> topology{32, 16, 8};

  std::cout << "Creating layers...\n";
  NeuralNetwork basicNet(topology, 0.01, input, target);

  std::string in;
  std::cout << "(Default)Train(t) or load(l)\n";
  std::cin >> in;

  if (in == "l") {
    std::cout << "Input filename\n";
    std::cin >> in;
    basicNet.importNetwork(in, input, target);
  } else {
    std::cout << "Input epochs\n";
    std::cin >> in;
    basicNet.train(std::stoi(in));

    basicNet.exportNetwork("weights.txt");
  }

  std::cout << "Starting inference...\n";

  Matrix result = basicNet.inference();
  result.print();
}
