#ifndef FSPACE_H
#define FSPACE_H

#include "Params.h"
#include "RandomForest.h"

class FSpace
{
public:

	Params * params;                                             // Access to the problem and dataset parameters
	RandomForest * randomForest;                                 // Access to the random forest serving as input
	std::vector<std::vector<double>> orderedHyperplaneLevels;    // Lists all hyperplane levels
	std::vector<int> codeBook;                                   // Codebook used to convert cells into indices
	std::vector<int> cells;                                      // Class of each cell. Indexed based on the codeBook
	long int nbCells;                                            // Number of cells

	// Auxiliary variables for some recursive functions
	std::vector<double> myCellValues;
	bool detectedDifference;
	int hypFeature, hypLevel;
	
	// Gets the kth value of the cell for a given hash code
	int keyToCell(int key, int k);

	// Generates the hash code for a region (useful for perfect hashing)
	int keyToHash(int keyBottomLeft, int keyTopRight);

	// Evaluates the majority class for each cell
	void enumerateCellsRecursion(int k, int myCellIndex);

	// Helper function to filter unnecessary hyperplanes
	void hyperplaneFilteringRecursion(int k, int myCellIndex);

	// Initializes the cells based on a list of hyperplanes
	void initializeCells(const std::vector<std::vector<double>> & hyperplanes, bool isFiltered);

	// Exports only the useful hyperplanes
	std::vector<std::vector<double>> exportUsefulHyperplanes();

	// Constructor
	FSpace(Params * params, RandomForest * randomForest) : params(params), randomForest(randomForest)
	{
		orderedHyperplaneLevels = std::vector<std::vector<double>>(params->nbFeatures);
		codeBook = std::vector<int>(params->nbFeatures, 1);
		myCellValues = std::vector<double>(params->nbFeatures);
	}
};

#endif
