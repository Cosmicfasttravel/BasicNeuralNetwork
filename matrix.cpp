#include "matrix.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <ostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

Matrix::Matrix(int rows, int cols) {
  if (rows < 0 || cols < 0) {
    throw std::out_of_range("Matrix dimensions cannot be negative!");
  }

  data.resize(rows * cols, 0.0);
  this->rows = rows;
  this->cols = cols;
}

double Matrix::getElement(int row, int col) const {
  if (row >= getRows() || col >= getCols() || row < 0 || col < 0) {
    throw std::out_of_range("Matrix dimensions invalid!");
  }

  return data[row * getCols() + col];
}
void Matrix::setElement(int row, int col, double value) {
  if (row >= getRows() || col >= getCols() || row < 0 || col < 0) {
    throw std::out_of_range("Matrix dimensions not in range!");
  }

  data[row * getCols() + col] = value;
}

int Matrix::getRows() const { return rows; }
int Matrix::getCols() const { return cols; }

void Matrix::setRows(int rows) { this->rows = rows; }
void Matrix::setCols(int cols) { this->cols = cols; }

Matrix Matrix::sumRows() const {
  Matrix result(1, getCols());

  for (int i = 0; i < getCols(); i++) {
    double sum = 0;
    for (int j = 0; j < getRows(); j++) {
      sum += getElement(j, i);
    }
    result.setElement(0, i, sum);
  }
  return result;
}

Matrix Matrix::transpose() const {
  Matrix transposed(getCols(), getRows());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      transposed.data[j * getRows() + i] = data[i * getCols() + j];
    }
  }
  transposed.setRows(cols);
  transposed.setCols(rows);
  return transposed;
}

Matrix Matrix::add(const Matrix &other) const {
  if (!(getRows() == other.getRows() && getCols() == other.getCols())) {
    throw std::invalid_argument("Matrices cannot be added!");
  }

  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) + other.getElement(i, j));
    }
  }
  return result;
}
Matrix Matrix::subtract(const Matrix &other) const {
  if (!(getRows() == other.getRows() && getCols() == other.getCols())) {
    throw std::invalid_argument("Matrices cannot be subtracted!");
  }

  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) - other.getElement(i, j));
    }
  }
  return result;
}
Matrix Matrix::multiply(const Matrix &other) const {
  if (!(getCols() == other.getRows())) {
    throw std::invalid_argument("Matrices cannot be multiplied!");
  }
  Matrix result(getRows(), other.getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < other.getCols(); j++) {
      double sum = 0;
      for (int k = 0; k < other.getRows(); k++) {
        sum += getElement(i, k) * other.getElement(k, j);
      }
      result.setElement(i, j, sum);
    }
  }
  return result;
}
Matrix Matrix::elementMultiply(const Matrix &other) const {
  if (!(getRows() == other.getRows() && getCols() == other.getCols())) {
    throw std::invalid_argument("Matrices cannot be multiplied!");
  }

  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) * other.getElement(i, j));
    }
  }
  return result;
}

Matrix Matrix::add(const double scalar) const {
  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) + scalar);
    }
  }
  return result;
}
Matrix Matrix::subtract(const double scalar) const {
  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) - scalar);
    }
  }
  return result;
}
Matrix Matrix::multiply(const double scalar) const {
  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) * scalar);
    }
  }
  return result;
}
Matrix Matrix::divide(const double scalar) const {
  if (scalar == 0)
    throw std::domain_error("Divided by 0!");
  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(i, j) / scalar);
    }
  }
  return result;
}

Matrix Matrix::broadcastAdd(const Matrix &other) const {
  Matrix result(getRows(), getCols());

  if (other.getRows() == 1 && other.getCols() == getCols()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) + other.getElement(0, j));
      }
    }
  } else if (other.getCols() == 1 && other.getRows() == getRows()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) + other.getElement(i, 0));
      }
    }
  } else {
    throw std::invalid_argument("Matrices cannot be broadcasted!");
  }
  return result;
}
Matrix Matrix::broadcastSubtract(const Matrix &other) const {
  Matrix result(getRows(), getCols());

  if (other.getRows() == 1 && other.getCols() == getCols()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) - other.getElement(0, j));
      }
    }
  } else if (other.getCols() == 1 && other.getRows() == getRows()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) - other.getElement(i, 0));
      }
    }
  } else {
    throw std::invalid_argument("Matrices cannot be broadcasted!");
  }
  return result;
}
Matrix Matrix::broadcastMultiply(const Matrix &other) const {
  Matrix result(getRows(), getCols());

  if (other.getRows() == 1 && other.getCols() == getCols()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) * other.getElement(0, j));
      }
    }
  } else if (other.getCols() == 1 && other.getRows() == getRows()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) * other.getElement(i, 0));
      }
    }
  } else {
    throw std::invalid_argument("Matrices cannot be broadcasted!");
  }
  return result;
}
Matrix Matrix::broadcastDivide(const Matrix &other) const {
  for (int i = 0; i < other.getRows(); i++) {
    for (int j = 0; j < other.getCols(); j++) {
      if (other.getElement(i, j) == 0) {
        throw std::domain_error("Divided by 0!");
      }
    }
  }

  Matrix result(getRows(), getCols());

  if (other.getRows() == 1 && other.getCols() == getCols()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) / other.getElement(0, j));
      }
    }
  } else if (other.getCols() == 1 && other.getRows() == getRows()) {
    for (int i = 0; i < getRows(); i++) {
      for (int j = 0; j < getCols(); j++) {
        result.setElement(i, j, getElement(i, j) / other.getElement(i, 0));
      }
    }
  } else {
    throw std::invalid_argument("Matrices cannot be broadcasted!");
  }
  return result;
}

Matrix Matrix::relu() const {
  Matrix result(getRows(), getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, std::max(0.0, getElement(i, j)));
    }
  }
  return result;
}
Matrix Matrix::reluDerivative() const {
  Matrix result(getRows(), getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      double element = getElement(i, j);
      result.setElement(i, j, (element > 0) ? 1.0 : 0.0);
    }
  }
  return result;
}

Matrix Matrix::leakyRelu() const {
  Matrix result(getRows(), getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j,
                        std::max(0.01 * getElement(i, j), getElement(i, j)));
    }
  }
  return result;
}
Matrix Matrix::leakyReluDerivative() const {
  Matrix result(getRows(), getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      double element = getElement(i, j);
      result.setElement(i, j, (element > 0) ? 1.0 : 0.01);
    }
  }
  return result;
}

Matrix Matrix::sigmoid() const {
  Matrix result(getRows(), getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, 1.0 / (1.0 + std::exp(-1.0 * getElement(i, j))));
    }
  }
  return result;
}
Matrix Matrix::sigmoidDerivative() const {
  Matrix result(getRows(), getCols());

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      double x = getElement(i, j);
      double sigmoidValue = (x >= 0.0) ? 1.0 / (1.0 + std::exp(-x))
                                       : std::exp(x) / (1.0 + std::exp(x));
      result.setElement(i, j, sigmoidValue * (1.0 - sigmoidValue));
    }
  }
  return result;
}

Matrix Matrix::mse(const Matrix &other) const {
  Matrix result = other - *(this);
  result = result.elementMultiply(result);
  return result;
}
Matrix Matrix::mseDerivative(const Matrix &other) const {
  return *(this) - other;
}

Matrix Matrix::getSubmatrix(int startRow, int amountRows) const {
  if (startRow < 0 || startRow + amountRows > getRows()) {
    throw std::out_of_range("Cannot get submatrix!");
  }
  Matrix result(amountRows, getCols());
  for (int i = 0; i < amountRows; i++) {
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(startRow + i, j));
    }
  }
  return result;
}
Matrix Matrix::shuffle() const {
  unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
  return shuffle(seed);
}
Matrix Matrix::shuffle(unsigned seed) const {
  std::vector<int> arr(getRows());
  for (int i = 0; i < getRows(); i++) {
    arr[i] = i;
  }
  std::shuffle(arr.begin(), arr.end(), std::default_random_engine(seed));

  Matrix result(getRows(), getCols());
  for (int i = 0; i < getRows(); i++) {
    int index = arr[i];
    for (int j = 0; j < getCols(); j++) {
      result.setElement(i, j, getElement(index, j));
    }
  }
  return result;
}

void Matrix::randomize(double min, double max) {
  static std::mt19937 gen(std::random_device{}());
  std::uniform_real_distribution<double> dist(min, max);

  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      setElement(i, j, dist(gen));
    }
  }
}

Matrix Matrix::operator+(const Matrix &other) const { return add(other); }
Matrix Matrix::operator+(const double scalar) const { return add(scalar); }
Matrix Matrix::operator-(const Matrix &other) const { return subtract(other); }
Matrix Matrix::operator-(const double scalar) const { return subtract(scalar); }
Matrix Matrix::operator*(const Matrix &other) const { return multiply(other); }
Matrix Matrix::operator*(const double scalar) const { return multiply(scalar); }
Matrix Matrix::operator/(const double scalar) const { return divide(scalar); }
Matrix Matrix::operator~() const { return transpose(); }
Matrix &Matrix::operator=(const Matrix &other) {
  if (this == &other)
    return *this;
  rows = other.rows;
  cols = other.cols;
  data = other.data;
  return *this;
}

double &Matrix::operator()(int row, int col) {
  if (row >= getRows() || col >= getCols() || row < 0 || col < 0) {
    throw std::out_of_range("Matrix dimensions out of bounds!");
  }
  return data[row * getCols() + col];
}
const double &Matrix::operator()(int row, int col) const {
  if (row >= getRows() || col >= getCols() || row < 0 || col < 0) {
    throw std::out_of_range("Matrix dimensions out of bounds!");
  }
  return data[row * getCols() + col];
}

std::ostream &operator<<(std::ostream &os, const Matrix &other) {
  int rows = other.getRows();
  int cols = other.getCols();

  os << "[";
  for (int i = 0; i < rows; i++) {
    if (i > 0)
      os << " ";
    os << "[";

    for (int j = 0; j < cols; j++) {
      os << other.getElement(i, j);
      if (j < cols - 1)
        os << ", ";
    }
    os << "]";
    if (i < rows - 1)
      os << "\n";
  }
  os << "]";
  os << "\n";
  return os;
}

void Matrix::print() const {
  int rows = getRows();
  int cols = getCols();

  std::cout << "[";
  for (int i = 0; i < rows; i++) {
    if (i > 0)
      std::cout << " ";
    std::cout << "[";

    for (int j = 0; j < cols; j++) {
      std::cout << getElement(i, j);
      if (j < cols - 1)
        std::cout << ", ";
    }
    std::cout << "]";
    if (i < rows - 1)
      std::cout << "\n";
  }
  std::cout << "]";
  std::cout << "\n";
}

void Matrix::printShape(const std::string label) const {
  std::cout << label << ": " << "(" << getRows() << " x " << getCols() << ")";
}

double Matrix::mean() const {
  double sum = 0;
  for (int i = 0; i < getRows(); i++) {
    for (int j = 0; j < getCols(); j++) {
      sum += getElement(i, j);
    }
  }
  return (sum) / (getRows() * getCols());
}

void Matrix::importMatrix(const std::string id, const std::string filename) {
  std::ifstream file(filename);
  if (!file.is_open())
    throw std::invalid_argument("Filename does not exist or failed to open!");

  std::string result;

  int count = 0;
  while (std::getline(file, result)) {
    if (result.rfind(id + " ", 0) == 0)
      break;
    count++;
  }

  for (char &c : result) {
    if (c == '{' || c == '}' || c == ',')
      c = ' ';
  }

  std::stringstream ss(result);

  std::string foundID;
  ss >> foundID;
  if (!(foundID == id))
    throw std::invalid_argument("IDs do not match or was not found!");

  int intRows, intCols;

  if (!(ss >> intRows >> intCols)) {
    throw std::invalid_argument("Invalid matrix dimensions");
  }

  Matrix imported(intRows, intCols);

  for (int r = 0; r < intRows; ++r) {
    for (int c = 0; c < intCols; ++c) {
      double val;
      if (!(ss >> val)) {
        throw std::invalid_argument("Not enough matrix elements");
      }
      imported(r, c) = val;
    }
  }

  *this = imported;
}

void Matrix::exportMatrix(const std::string id,
                          const std::string filename) const {
  std::ofstream file(filename, std::ios::app);

  if (!file.is_open())
    throw std::invalid_argument("Could not open file");

  file << id << " ";

  file << "{" << getRows() << ", " << getCols() << "}" << " {";
  for (int i = 0; i < getRows(); i++) {
    file << "{";
    for (int j = 0; j < getCols(); j++) {
      if (j == getCols() - 1)
        file << getElement(i, j);
      else
        file << getElement(i, j) << ", ";
    }
    if (i == getRows() - 1)
      file << "}";
    else
      file << "}, ";
  }
  file << "}\n";
}
