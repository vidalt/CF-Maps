CXXFLAGS ?= -O3
BIN_NAME ?= bornAgain7
OBJECTS = main.o BornAgainDecisionTree.o InnerApproximation.o FSpace.o RandomForest.o

.PHONY: all clean
all: $(BIN_NAME)

# Both entry points select the algorithm at runtime with -obj.
$(BIN_NAME): $(OBJECTS)
	$(CXX) $(LDFLAGS) -pthread -o $@ $^ $(LDLIBS)

%.o: %.cpp $(wildcard *.h) makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -pthread -c -o $@ $<

clean:
	$(RM) $(OBJECTS) bornAgain6 bornAgain7
