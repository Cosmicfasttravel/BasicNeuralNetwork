#ifndef MATRIX
#define MATRIX
#include <vector>
#include <string>
#include <ostream>

class Matrix{
    public:
        Matrix(int rows, int cols);

        double getElement(int row, int col) const;
        void setElement(int row, int col, double value);

        int getRows() const;
        int getCols() const;
        void setRows(int rows);
        void setCols(int cols);
        
        Matrix sumRows() const;

        Matrix transpose() const;
        Matrix add(const Matrix& other) const;
        Matrix subtract(const Matrix& other) const;
        Matrix multiply(const Matrix& other) const;
        Matrix elementMultiply(const Matrix& other) const;

        Matrix add(const double scalar) const;
        Matrix subtract(const double scalar) const;
        Matrix multiply(const double scalar) const;
        Matrix divide(const double scalar) const;

        Matrix broadcastAdd(const Matrix& other) const;
        Matrix broadcastSubtract(const Matrix& other) const;
        Matrix broadcastMultiply(const Matrix& other) const;
        Matrix broadcastDivide(const Matrix& other) const;

        Matrix relu() const;
        Matrix reluDerivative() const;
        Matrix sigmoid() const;
        Matrix sigmoidDerivative() const;

        Matrix mse(const Matrix& other) const;
        Matrix mseDerivative(const Matrix& other) const;

        Matrix getSubmatrix(int startRow, int amountRows) const;

        Matrix shuffle() const;
        Matrix shuffle(unsigned seed) const;

        void randomize(double min, double max);

        Matrix operator+(const Matrix& other) const;
        Matrix operator+(const double scalar) const;
        Matrix operator-(const Matrix& other) const;
        Matrix operator-(const double scalar) const;
        Matrix operator*(const Matrix& other) const;
        Matrix operator*(const double scalar) const;
        Matrix operator/(const double scalar) const;
        Matrix operator~() const;
        Matrix& operator=(const Matrix& other);

        double& operator()(int row, int col);
        const double& operator()(int row, int col) const;

        friend std::ostream& operator<<(std::ostream& os, const Matrix& other);

        void print() const;
        void printShape(const std::string label = "") const;
        double mean() const;

    private:
        std::vector<double> data;

        int rows;
        int cols;

};

#endif //MATRIX
