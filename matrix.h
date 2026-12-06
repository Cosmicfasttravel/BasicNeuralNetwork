#ifndef MATRIX
#define MATRIX
#include <vector>

class Matrix {
    public:
    std::vector<std::vector<double>> data; // 2D vector to store the matrix data

    Matrix();
    Matrix(int rows, int cols);
    
    double getElement(int row, int col) const;
    void setElement(int row, int col, double value);
    double getElement(int row, int col, const std::vector<std::vector<double>>& m) const;
    void setElement(int row, int col, double value, std::vector<std::vector<double>>& m) const;

    int getRows() const;
    int getRows(const std::vector<std::vector<double>>& m) const;
    int getCols() const; 
    int getCols(const std::vector<std::vector<double>>& m) const; 

    void transpose();
    void transpose(std::vector<std::vector<double>>& m) const;

    void add(const std::vector<std::vector<double>>& other);
    void add(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;
    void subtract(const std::vector<std::vector<double>>& other);
    void subtract(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;
    void multiply(const std::vector<std::vector<double>>& other);
    void multiply(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;
    void elementMultiply(const std::vector<std::vector<double>>& other);
    void elementMultiply(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;

    void scalarAdd(double scalar);
    void scalarAdd(double scalar, std::vector<std::vector<double>>& m) const;
    void scalarSub(double scalar);
    void scalarSub(double scalar, std::vector<std::vector<double>>& m) const;
    void scalarMultiply(double scalar);
    void scalarMultiply(double scalar, std::vector<std::vector<double>>& m) const;
    void scalarDivide(double scalar);
    void scalarDivide(double scalar, std::vector<std::vector<double>>& m) const;

    void broadcastAdd(const std::vector<std::vector<double>>& other);
    void broadcastAdd(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;
    void broadcastSub(const std::vector<std::vector<double>>& other);
    void broadcastSub(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const; 
    void broadcastMultiply(const std::vector<std::vector<double>>& other);
    void broadcastMultiply(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;
    void broadcastDivide(const std::vector<std::vector<double>>& other);
    void broadcastDivide(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const;

    std::vector<std::vector<double>> operator+(const std::vector<std::vector<double>>& other) const;
    std::vector<std::vector<double>> operator+(const double scalar) const;
    std::vector<std::vector<double>> operator-(const std::vector<std::vector<double>>& other) const;
    std::vector<std::vector<double>> operator-(const double scalar) const;
    std::vector<std::vector<double>> operator*(const std::vector<std::vector<double>>& other) const;
    std::vector<std::vector<double>> operator*(const double scalar) const;
    std::vector<std::vector<double>> operator/(const double scalar) const;
    std::vector<std::vector<double>> operator~() const;

    void print() const;
    void print(std::vector<std::vector<double>>& m) const;

    private:
    
};





#endif //Matrix