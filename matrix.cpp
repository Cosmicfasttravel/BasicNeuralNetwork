#include "matrix.h"
#include <iostream>

Matrix::Matrix() {}
Matrix::Matrix(int rows, int cols){
    if(rows >= 0 && cols >= 0) data.resize(rows, std::vector<double>(cols, 0));
}

double Matrix::getElement(int row, int col) const{
    if(row >= getRows() || col >= getCols()) return 0;
    if(row < 0 || col < 0) return 0;
    return data[row][col];
}
double Matrix::getElement(int row, int col, const std::vector<std::vector<double>>& m) const{
    if(row >= getRows(m) || col >= getCols(m)) return 0;
    if(row < 0 || col < 0) return 0;
    return m[row][col];
}
void Matrix::setElement(int row, int col, double value) {
    if(row >= getRows() || col >= getCols()) return;
    if(row < 0 || col < 0) return;
    data[row][col] = value;
}
void Matrix::setElement(int row, int col, double value, std::vector<std::vector<double>>& m) const{
    if(row >= getRows(m) || col >= getCols(m)) return;
    if(row < 0 || col < 0) return;
    m[row][col] = value;
}

int Matrix::getRows() const{
    return data.size();
}
int Matrix::getRows(const std::vector<std::vector<double>>& m) const{
    return m.size();
}
int Matrix::getCols() const{
    return data[0].size();
}
int Matrix::getCols(const std::vector<std::vector<double>>& m) const{
    return m[0].size();
}

void Matrix::transpose(){
    std::vector<std::vector<double>> transposed(getCols(), std::vector<double>(getRows()));
    for(int i = 0; i < data.size(); i++){
        for (int j = 0; j < data[0].size(); j++){
            transposed[j][i] = data[i][j];
        }
    }
    data = transposed;
}
void Matrix::transpose(std::vector<std::vector<double>>& m) const{
    std::vector<std::vector<double>> transposed(getCols(), std::vector<double>(getRows()));
    for(int i = 0; i < m.size(); i++){
        for (int j = 0; j < m[0].size(); j++){
            transposed[j][i] = m[i][j];
        }
    }
    m = transposed;
}

void Matrix::add(const std::vector<std::vector<double>>& other){
    if(!(getRows() == getRows(other) && getCols() == getCols(other))) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) + getElement(i, j, other), result);
        }
    }
    data = result;
}
void Matrix::add(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(m) == getRows(other) && getCols(m) == getCols(other))) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) + getElement(i, j, other), result);
        }
    }
    m = result;
}
void Matrix::subtract(const std::vector<std::vector<double>>& other){
    if(!(getRows() == getRows(other) && getCols() == getCols(other))) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) - getElement(i, j, other), result);
        }
    }
    data = result;
}
void Matrix::subtract(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(m) == getRows(other) && getCols(m) == getCols(other))) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) - getElement(i, j, other), result);
        }
    }
    m = result;
}
void Matrix::multiply(const std::vector<std::vector<double>>& other){
    if(!(getCols() == getRows(other))) {
        std::cerr << "Matrices cannot be multiplied!"; 
        return;
    }
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols(other)));

    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(other); j++){
            double sum = 0;
            for(int k = 0; k < getRows(other); k++){
                sum += getElement(i, k) * getElement(k, j, other);
            }
            setElement(i, j, sum, result);
        }
    }
    data = result;
}
void Matrix::multiply(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getCols() == getRows(other))) {
        std::cerr << "Matrices cannot be multiplied!"; 
        return;
    }
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols(other)));

    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(other); j++){
            double sum = 0;
            for(int k = 0; k < getRows(other); k++){
                sum += getElement(i, k) * getElement(k, j, other);
            }
            setElement(i, j, sum, result);
        }
    }
    m = result;
}
void Matrix::elementMultiply(const std::vector<std::vector<double>>& other){
    if(!(getRows() == getRows(other) && getCols() == getCols(other))) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) * getElement(i, j, other), result);
        }
    }
    data = result;
}
void Matrix::elementMultiply(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(m) == getRows(other) && getCols(m) == getCols(other))) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) * getElement(i, j, other), result);
        }
    }
    m = result;
}

void Matrix::scalarAdd(double scalar){
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));
    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) + scalar, result);
        }
    }
    data = result;
}
void Matrix::scalarAdd(double scalar, std::vector<std::vector<double>>& m) const{
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));
    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) + scalar, result);
        }
    }
    m = result;
}
void Matrix::scalarSub(double scalar){
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));
    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) - scalar, result);
        }
    }
    data = result;
}
void Matrix::scalarSub(double scalar, std::vector<std::vector<double>>& m) const{
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));
    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) - scalar, result);
        }
    }
    m = result;
}
void Matrix::scalarMultiply(double scalar){
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));
    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) * scalar, result);
        }
    }
    data = result;
}
void Matrix::scalarMultiply(double scalar, std::vector<std::vector<double>>& m) const{
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));
    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) * scalar, result);
        }
    }
    m = result;
}
void Matrix::scalarDivide(double scalar){
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));
    for(int i = 0; i < getRows(); i++){
        for(int j = 0; j < getCols(); j++){
            setElement(i, j, getElement(i, j) / scalar, result);
        }
    }
    data = result;
}
void Matrix::scalarDivide(double scalar, std::vector<std::vector<double>>& m) const{
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));
    for(int i = 0; i < getRows(m); i++){
        for(int j = 0; j < getCols(m); j++){
            setElement(i, j, getElement(i, j, m) / scalar, result);
        }
    }
    m = result;
}

void Matrix::broadcastAdd(const std::vector<std::vector<double>>& other){
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    if(getRows(other) == 1 && getCols(other) == getCols()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) + getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) + getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    data = result;
}
void Matrix::broadcastAdd(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    if(getRows(other) == 1 && getCols(other) == getCols(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) + getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) + getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    m = result;
}
void Matrix::broadcastSub(const std::vector<std::vector<double>>& other){
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    if(getRows(other) == 1 && getCols(other) == getCols()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) - getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) - getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    data = result;
}
void Matrix::broadcastSub(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    if(getRows(other) == 1 && getCols(other) == getCols(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) - getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) - getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    m = result;
}
void Matrix::broadcastMultiply(const std::vector<std::vector<double>>& other){
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    if(getRows(other) == 1 && getCols(other) == getCols()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) * getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) * getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    data = result;
}
void Matrix::broadcastMultiply(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    if(getRows(other) == 1 && getCols(other) == getCols(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) * getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) * getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    m = result;
}
void Matrix::broadcastDivide(const std::vector<std::vector<double>>& other){
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(), std::vector<double>(getCols()));

    if(getRows(other) == 1 && getCols(other) == getCols()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) / getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows()){
        for(int i = 0; i < getRows(); i++){
            for(int j = 0; j < getCols(); j++){
                setElement(i, j, getElement(i, j) / getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    data = result;
}
void Matrix::broadcastDivide(const std::vector<std::vector<double>>& other, std::vector<std::vector<double>>& m) const{
    if(!(getRows(other) == 1 || getCols(other) == 1)) return;
    std::vector<std::vector<double>> result(getRows(m), std::vector<double>(getCols(m)));

    if(getRows(other) == 1 && getCols(other) == getCols(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) / getElement(0, j, other), result);
            }
        }
    }
    else if(getCols(other) == 1 && getRows(other) == getRows(m)){
        for(int i = 0; i < getRows(m); i++){
            for(int j = 0; j < getCols(m); j++){
                setElement(i, j, getElement(i, j, m) / getElement(i, 0, other), result);
            }
        }
    }
    else{
        return;
    }
    m = result;
}

std::vector<std::vector<double>> Matrix::operator+(const std::vector<std::vector<double>>& other) const{
    std::vector<std::vector<double>> result = this->data;
    add(other, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator+(const double scalar) const{
    std::vector<std::vector<double>> result = this->data;
    scalarAdd(scalar, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator-(const std::vector<std::vector<double>>& other) const{
    std::vector<std::vector<double>> result = this->data;
    subtract(other, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator-(const double scalar) const{
    std::vector<std::vector<double>> result = this->data;
    scalarSub(scalar, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator*(const std::vector<std::vector<double>>& other) const{
    std::vector<std::vector<double>> result = this->data;
    multiply(other, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator*(const double scalar) const{
    std::vector<std::vector<double>> result = this->data;
    scalarMultiply(scalar, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator/(const double scalar) const{
    std::vector<std::vector<double>> result = this->data;
    scalarDivide(scalar, result);
    return result;
}
std::vector<std::vector<double>> Matrix::operator~() const{
    std::vector<std::vector<double>> result = this->data;
    transpose(result);
    return result;
}

void Matrix::print() const{
    int rows = getRows();
    int cols = getCols();

    std::cout << "[";
    for(int i = 0; i < rows; i++){
        if(i > 0) std::cout << " ";
        std::cout << "[";

        for(int j = 0; j < cols; j++){
            std::cout << getElement(i, j);
            if(j < cols - 1) std::cout << ", ";
        }
        std::cout << "]";
        if(i < rows - 1) std::cout << "\n";
    }
    std::cout << "]";
    std::cout << "\n";
}
void Matrix::print(std::vector<std::vector<double>>& m) const{
    int rows = getRows(m);
    int cols = getCols(m);

    std::cout << "[";
    for(int i = 0; i < rows; i++){
        if(i > 0) std::cout << " ";
        std::cout << "[";

        for(int j = 0; j < cols; j++){
            std::cout << getElement(i, j, m);
            if(j < cols - 1) std::cout << ", ";
        }
        std::cout << "]";
        if(i < rows - 1) std::cout << "\n";
    }
    std::cout << "]";
    std::cout << "\n";
}


