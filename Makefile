CXX = g++
CXXFLAGS = -O3 -Wall -std=c++17
TARGET = nn
SRCS = main.cpp dense_layer.cpp matrix.cpp neural_network.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
