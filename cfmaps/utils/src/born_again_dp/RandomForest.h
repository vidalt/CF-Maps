#ifndef RANDOMFOREST_H
#define RANDOMFOREST_H

#include "Params.h"

struct Node
{
	enum {NODE_NULL, NODE_LEAF, NODE_INTERNAL} nodeType = NODE_NULL;	// Node type
	int splitFeature = -1;											    // Split feature
	double splitValue = -1.e30;											// Split threshold (<= goes to left branch, > goes to right branch)
	int classification = -1;											// Majority class (selects the class of smallest index in case of tie)
	std::vector<double> probabilities = std::vector<double>(0);			// Class probabilities (in the same order as the class indices)
	int nodeID = -1;                                                    // Index of the node
	int leftChild = -1;                                                 // Index of the left child
	int rightChild = -1;                                                // Index of the right child
	int depth = -1;                                                     // Depth of this node                     
	int certified = 1;                                                  // 1 if this BA leaf is certified faithful, 0 otherwise
};

struct LeafRegion
{
	std::vector<std::pair<int, int>> range; // A pair of vectors representing the coordinates of the region
	short int classification;	  // Class associated to this region
	int leafNodeIndex = -1;      // Index of the corresponding leaf node in the original tree
	LeafRegion() {};
};

class RandomForest
{

private:

	// Access to the problem and dataset parameters
	Params * params;

public:


	// Lists all hyperplane levels for each dimension d
	std::vector<std::vector<double>> orderedHyperplanes;

	// Random forest, represented as a vector of trees
	std::vector<std::vector <Node>> trees;

	// Leaves of the random forest represented as regions
	std::vector<std::vector<LeafRegion>> leafRegions;

	// Cached cell ranges corresponding to 0 and 1 for one-hot features
	std::vector<int> oneHotZeroMaxCell;
	std::vector<int> oneHotOneMinCell;

	// Vector of class probabilities, to optimize a bit the code
	std::vector <double> probClasses;

	// Temporary structure used in the region calculation procedure
	LeafRegion myLeaf;

	// Recursive procedure to compute the leaf regions
	void computeLeafRegions(int t, int i);

	// Returns the majority class associated to a sample
	int majorityClass(const std::vector<double> & mySample);

	// Greedy lower bound: checks whether the current region may still contain a point classified as desiredClass
	bool existsPointWithClassLowerBound(const std::vector<unsigned short int> & bottomLeftCell, const std::vector<unsigned short int> & topRightCell, int desiredClass);

	// Collects all hyperplane levels
	std::vector<std::vector<double>> getHyperplanes();
	
	// Constructor
	RandomForest(Params * params, std::ifstream & inputFile);
};
#endif
