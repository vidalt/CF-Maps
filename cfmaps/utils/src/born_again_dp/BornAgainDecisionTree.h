#ifndef BORNAGAINDECISIONTREE_H
#define BORNAGAINDECISIONTREE_H

#include "Params.h"
#include "RandomForest.h"
#include "FSpace.h"
#include <set>


#define BIG_M 100000 // Weight attributed to the depth in objective 2 (optimize weight then number of leaves)

struct CertifiedHyperRectangle
{
	std::vector<unsigned short int> lowCell;  // Inclusive lower cell index for each feature
	std::vector<unsigned short int> highCell; // Inclusive upper cell index for each feature
	std::vector<double> classScores;          // Accumulated class scores, or conservative scores after merging
	int classification = -1;         // Certified majority class
	int certifiedAfterTrees = 0;     // Number of RF trees processed before certification
	int certificateType = 0;         // 1 = majority threshold, 2 = remaining-tree bound, 3 = final exact scores, 4/5 = subtree bound, 6 = merged
};

class BornAgainDecisionTree
{
private:
	
	Params * params;				                                    // Access to the problem and dataset parameters
	RandomForest * randomForest;	                                    // Access to the random forest serving as input
	FSpace fspaceOriginal;									            // Original feature space
	FSpace fspaceFinal;										            // Feature space after filtering unnecessary hyperplanes


	// Variables used by the heuristic BA trees
	std::vector<std::vector<double>> orderedHyperplaneLevelsHeuristic;  // Ordered hyperplane values for each feature
	std::vector<unsigned short int> bottomLeftCell;                     // Bottom left cell (for the heuristic)
	std::vector<unsigned short int> topRightCell;			            // Top right cell (for the heuristic)
	std::vector<std::vector<unsigned short int>> sampledCellsIndices;   // vector of cell indices representing the samples (for the heuristic)
	std::vector<unsigned short int> classSampledCells;                  // class of the sampled cells
	std::set<int> nonTrivialFeatures;                                   // Contains the list of features which are not restricted to a single index
	std::set<int> nonTrivialFeaturesBeforeSplits;                       // Contains the list of features which are not restricted to a single index (not updated when splitting)
	std::vector<int> oneHotZeroMaxCell;                                 // Last cell index corresponding to value 0 for each one-hot feature
	std::vector<int> oneHotOneMinCell;                                  // First cell index corresponding to value 1 for each one-hot feature
	std::vector<unsigned char> oneHotFeatureCanBeZeroCurrent;
	std::vector<unsigned char> oneHotFeatureCanBeOneCurrent;
	std::vector<int> oneHotZeroSampleTopCell;
	std::vector<int> oneHotOneSampleBottomCell;
	std::vector<int> oneHotGroupCanBeOneCountCurrent;
	std::vector<int> oneHotGroupForcedFeatureCurrent;
	std::vector<std::vector<int>> oneHotGroupCandidateOneFeaturesCurrent;
	std::vector<int> heuristicIndependentFeatures;
	bool useTrainingDataHeuristic = false;                              // Enables the training-data-guided split path
	std::vector<std::vector<unsigned short int>> heuristicTrainingCellIndices;
	std::vector<unsigned short int> heuristicTrainingClasses;
	std::vector<int> heuristicRootTrainingSampleIndices;
	std::vector<int> heuristicRootManufacturedSampleIndices;
	std::vector<std::vector<int>> heuristicSplitThresholdTemplate;
	std::vector<std::vector<int>> heuristicKPathNodeSplitIndex;
	// [tree suffix][candidate class][competing class]: conservative lower
	// bound on the remaining forest margin probability[candidate]-probability[competitor].
	std::vector<std::vector<std::vector<double>>> heuristicKPathMinPairMarginSuffix;
	enum HeuristicSplitStrategy
	{
		SPLIT_FOREST_FREQUENCY = 1,
		SPLIT_REACHABLE_LEAF_BALANCE = 2
	};

	// The regions are maintained contiguously in a vector using a perfect hash
	// This demonstrated a better memory performance than an unordered_map for obj 1 and 2
	std::vector<std::vector<unsigned int>> regions;

	// Born-again tree produced by the algorithm, using the same internal representation as scikit-learn
	std::vector<Node> rebornTree;

	// Run statistics
	unsigned long int iterationsDP;
	unsigned long int regionsMemorizedDP;
	unsigned int finalObjective;
	unsigned int finalSplits;
	unsigned int finalLeaves;
	unsigned int finalDepth;

	unsigned long int heuristicPreFilterChecks = 0;
	unsigned long int heuristicExactMipChecks = 0;
	unsigned long int heuristicExactMipSkippedBySize = 0;
	unsigned long int heuristicImpuritiesDetectedByMip = 0;
	unsigned long int heuristicLowerBoundChecks = 0;
	unsigned long int heuristicImpuritiesDetectedByLowerBound = 0;
	unsigned long int heuristicForestSplits = 0;
	unsigned long int heuristicFallbackSplits = 0;
	unsigned long int heuristicKPathChecks = 0;
	unsigned long int heuristicKPathCertified = 0;
	unsigned long int heuristicKPathRejected = 0;
	unsigned long int heuristicKPathNodes = 0;
	unsigned long int heuristicProgressInterval = 0;
	int heuristicLowerBoundMaxFeatures = -1;
	int heuristicExactMipMaxFeatures = 16;
	int heuristicSplitStrategy = SPLIT_FOREST_FREQUENCY;
	bool heuristicKPathEnabled = false;
	long double originalGridCellsReported = 0.0L;
	long double originalFeasibleCellUpperBoundReported = 0.0L;
	long double filteredGridCellsReported = 0.0L;
	long double filteredFeasibleCellUpperBoundReported = 0.0L;
	
	// Dynamic programming procedure to reconstruct the decision tree -- optimizing the depth of the tree (D)
	unsigned int dynamicProgrammingOptimizeDepth(int indexBottom, int indexTop);

	// Dynamic programming procedure to reconstruct the decision tree -- optimizing the number of splits in the tree -- equivalent to optimizing the number of leaves (L)
	unsigned int dynamicProgrammingOptimizeNbSplits(int indexBottom, int indexTop);

	// Dynamic programming procedure to reconstruct the decision tree -- optimizing the depth and then the number of splits as a secondary objective (DL)
	unsigned int dynamicProgrammingOptimizeDepthThenNbSplits(int indexBottom, int indexTop);

	// Helper methods used by the heuristic with one-hot encoded features
	void refreshFeatureStateHeuristic(int feature);
	void setSampledCellValueHeuristic(int sampleIndex, int feature, int cellIndex);
	int classifyCellIndicesHeuristic(const std::vector<unsigned short int> & cellIndices) const;
	bool featureCanBeZeroHeuristic(int feature) const;
	bool featureCanBeOneHeuristic(int feature) const;
	bool setFeatureToZeroHeuristic(int feature);
	bool setFeatureToOneHeuristic(int feature);
	bool applyOneHotConstraintsHeuristic();
	void rebuildOneHotStateHeuristic();
	bool sampleOneHotGroupHeuristic(int groupIndex, int sampleIndex);
	void sampleCellsHeuristic(unsigned int nbCells);
	bool splitBranchIsFeasibleHeuristic(int splitFeature, unsigned short int newBottom, unsigned short int newTop) const;
	void loadTrainingDataHeuristic();
	std::vector<int> filterSampleIndicesForCurrentRegionHeuristic(
		const std::vector<std::vector<unsigned short int>> & sampleCellIndices,
		const std::vector<int> & candidateSampleIndices,
		const std::vector<int> & changedFeatures) const;
	std::vector<int> filterTrainingSamplesForCurrentRegionHeuristic(
		const std::vector<int> & candidateSampleIndices,
		const std::vector<int> & changedFeatures) const;
	bool findForestSplitHeuristic(
		const std::vector<unsigned short int> & low,
		const std::vector<unsigned short int> & high,
		int & bestSplitFeature,
		unsigned short int & bestSplitLevel) const;
	bool findFallbackSplitHeuristic(
		int & bestSplitFeature,
		unsigned short int & bestSplitLevel) const;
	int certifyCurrentRegionKPathHeuristic(
		int & suggestedSplitFeature,
		unsigned short int & suggestedSplitLevel) const;
	void buildHeuristicInternal(bool trainingDataFirst);
	std::vector<bool> getUsedFeaturesInForest() const;
	long double computeTypedFeasibleCellUpperBound(const std::vector<std::vector<double>> & hyperplanes, const std::vector<bool> & featureUsedInForest) const;

	// Recursive procedure for the heuristic construction of the decision tree
	int recursiveHelperHeuristic(
		unsigned int currentDepth,
		const std::vector<int> & trainingSampleIndices,
		const std::vector<int> & manufacturedSampleIndices);

	// Final procedure to extract the final solution from the DP memory
	int collectResultDP(int indexBottom, int indexTop, unsigned int optValue, unsigned int currentDepth);

public:

    // Main procedure: Building the reborn decision tree (using an exact algorithm) -- the result is guaranteed to have the smallest size and to be faithful
    void buildOptimal();

	// Main procedure: Building the reborn decision tree (using an heuristic based on data manufacturing + an oracle) -- the result is still guaranteed to be faithful
	void buildHeuristic();
	void buildTrainingDataHeuristic();
	void buildWorstCasePruned();
	void buildInnerApproximation();

	// Displays some statistics about the run
	void displayRunStatistics();

	// Exports some statistics about the run in a file
	void exportRunStatistics(std::string fileName);

	// Exports the born-again tree in a file
	void exportBATree(std::string fileName);

	// Constructor
	BornAgainDecisionTree(Params * params, RandomForest * randomForest): params(params), randomForest(randomForest), fspaceOriginal(params, randomForest), fspaceFinal(params, randomForest){};
};

#endif
