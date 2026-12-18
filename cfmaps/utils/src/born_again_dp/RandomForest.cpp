#include "RandomForest.h"

#include <sstream>

namespace
{
	struct LeafCandidate
	{
		int leafRegionIndex;
		double score;
	};
}

int RandomForest::majorityClass(const std::vector<double> & mySample)
{
	for (int c = 0; c < params->nbClasses; c++)
		probClasses[c] = 0.0;

	for (int t = 0; t < params->nbTrees; t++)
	{
		int i = 0; // Start at the root node and descend
		while (trees[t][i].nodeType == Node::NODE_INTERNAL)
		{
			int splitFeature = trees[t][i].splitFeature;
			double splitValue = trees[t][i].splitValue;
			if (mySample[splitFeature] <= splitValue) i = trees[t][i].leftChild;
			else i = trees[t][i].rightChild;
		}
		for (int c = 0; c < params->nbClasses; c++)
			probClasses[c] += trees[t][i].probabilities[c];
	}
	// Finding the soft voting majority class (the one with highest probability, tie-breaking by smallest index)
	double maxProb = 0.0;
	int majorityClass = -1;
	for (int c = 0; c < params->nbClasses; c++)
		if (probClasses[c] > maxProb)
		{
			maxProb = probClasses[c];
			majorityClass = c;
		}
	return majorityClass;
}

void RandomForest::computeLeafRegions(int t, int i)
{
	if (trees[t][i].nodeType == Node::NODE_LEAF)
	{
		myLeaf.classification = trees[t][i].classification;
		myLeaf.leafNodeIndex = i;
		leafRegions[t].push_back(myLeaf);
	}
	else
	{
		int splitAttribute = trees[t][i].splitFeature;
		double splitValue = trees[t][i].splitValue;
		int splitValueIndex = std::distance(orderedHyperplanes[splitAttribute].begin(), std::find(orderedHyperplanes[splitAttribute].begin(), orderedHyperplanes[splitAttribute].end(), splitValue));

		int temp = myLeaf.range[splitAttribute].second;
		myLeaf.range[splitAttribute].second = std::min(myLeaf.range[splitAttribute].second, splitValueIndex);
		computeLeafRegions(t, trees[t][i].leftChild); // Call on left child
		myLeaf.range[splitAttribute].second = temp;

		int temp2 = myLeaf.range[splitAttribute].first;
		myLeaf.range[splitAttribute].first = std::max<int>(myLeaf.range[splitAttribute].first, splitValueIndex + 1);
		computeLeafRegions(t, trees[t][i].rightChild); // Call on right child
		myLeaf.range[splitAttribute].first = temp2;
	}
}

bool RandomForest::existsPointWithClassLowerBound(const std::vector<unsigned short int> & bottomLeftCell, const std::vector<unsigned short int> & topRightCell, int desiredClass)
{
	if (desiredClass < 0 || desiredClass >= params->nbClasses) return false;
	if ((int)bottomLeftCell.size() != params->nbFeatures || (int)topRightCell.size() != params->nbFeatures) return false;

	auto applyOneHotConstraintsToRange = [this](std::vector<std::pair<int, int>> & range) -> bool
	{
		if (!params->hasOneHotGroups) return true;

		for (const std::vector<int> & group : params->oneHotGroups)
		{
			int fixedFeatureToOne = -1;
			int nbFeaturesThatCanBeOne = 0;
			int lastFeatureThatCanBeOne = -1;
			for (int feature : group)
			{
				bool canBeZero = oneHotZeroMaxCell[feature] >= 0
					&& range[feature].first <= std::min(range[feature].second, oneHotZeroMaxCell[feature]);
				bool canBeOne = oneHotOneMinCell[feature] != INT_MAX
					&& std::max(range[feature].first, oneHotOneMinCell[feature]) <= range[feature].second;

				if (!canBeZero && !canBeOne) return false;
				if (canBeOne)
				{
					nbFeaturesThatCanBeOne++;
					lastFeatureThatCanBeOne = feature;
				}
				if (!canBeZero && canBeOne)
				{
					if (fixedFeatureToOne != -1 && fixedFeatureToOne != feature) return false;
					fixedFeatureToOne = feature;
				}
			}

			if (fixedFeatureToOne == -1 && nbFeaturesThatCanBeOne == 0) return false;

			if (fixedFeatureToOne != -1)
			{
				if (oneHotOneMinCell[fixedFeatureToOne] == INT_MAX) return false;
				range[fixedFeatureToOne].first = std::max(range[fixedFeatureToOne].first, oneHotOneMinCell[fixedFeatureToOne]);
				for (int feature : group)
					if (feature != fixedFeatureToOne)
					{
						if (oneHotZeroMaxCell[feature] < 0 || range[feature].first > oneHotZeroMaxCell[feature]) return false;
						range[feature].second = std::min(range[feature].second, oneHotZeroMaxCell[feature]);
					}
			}
			else if (nbFeaturesThatCanBeOne == 1)
			{
				if (oneHotOneMinCell[lastFeatureThatCanBeOne] == INT_MAX || range[lastFeatureThatCanBeOne].second < oneHotOneMinCell[lastFeatureThatCanBeOne]) return false;
				range[lastFeatureThatCanBeOne].first = std::max(range[lastFeatureThatCanBeOne].first, oneHotOneMinCell[lastFeatureThatCanBeOne]);
			}
		}

		return true;
	};

	auto intersectLeafWithRange = [this](const LeafRegion & leaf, const std::vector<std::pair<int, int>> & currentRange, std::vector<std::pair<int, int>> & intersection) -> bool
	{
		intersection = currentRange;
		for (int feature = 0; feature < params->nbFeatures; feature++)
		{
			intersection[feature].first = std::max(intersection[feature].first, leaf.range[feature].first);
			intersection[feature].second = std::min(intersection[feature].second, leaf.range[feature].second);
			if (intersection[feature].first > intersection[feature].second) return false;
		}
		return true;
	};

	std::vector<std::pair<int, int>> initialRange(params->nbFeatures);
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		if (bottomLeftCell[feature] > topRightCell[feature]) return false;
		initialRange[feature] = { (int)bottomLeftCell[feature], (int)topRightCell[feature] };
	}
	if (!applyOneHotConstraintsToRange(initialRange)) return false;

	std::vector<std::vector<LeafCandidate>> candidatesPerTree(params->nbTrees);
	std::vector<double> bestTreeScore(params->nbTrees, 0.0);
	std::vector<int> orderedTrees;
	orderedTrees.reserve(params->nbTrees);
	double remainingUpperBound = 0.0;

	for (int t = 0; t < params->nbTrees; t++)
	{
		for (int i = 0; i < (int)leafRegions[t].size(); i++)
		{
			const LeafRegion & leaf = leafRegions[t][i];
			if (leaf.classification != desiredClass) continue;

			bool overlapsInitialRange = true;
			for (int feature = 0; feature < params->nbFeatures; feature++)
				if (leaf.range[feature].first > initialRange[feature].second || leaf.range[feature].second < initialRange[feature].first)
				{
					overlapsInitialRange = false;
					break;
				}
			if (!overlapsInitialRange) continue;

			double score = trees[t][leaf.leafNodeIndex].probabilities[desiredClass];
			candidatesPerTree[t].push_back({ i, score });
		}

		if (!candidatesPerTree[t].empty())
		{
			std::sort(candidatesPerTree[t].begin(), candidatesPerTree[t].end(),
				[](const LeafCandidate & lhs, const LeafCandidate & rhs) { return lhs.score > rhs.score; });
			bestTreeScore[t] = candidatesPerTree[t][0].score;
			remainingUpperBound += bestTreeScore[t];
			orderedTrees.push_back(t);
		}
	}

	const double threshold = 0.5 * (double)params->nbTrees;
	if (remainingUpperBound <= threshold) return false;

	std::sort(orderedTrees.begin(), orderedTrees.end(),
		[&bestTreeScore](int lhs, int rhs) { return bestTreeScore[lhs] > bestTreeScore[rhs]; });

	double probabilityScore = 0.0;
	std::vector<std::pair<int, int>> currentRange = initialRange;
	std::vector<std::pair<int, int>> candidateRange;
	for (int treeIndex : orderedTrees)
	{
		if (probabilityScore + remainingUpperBound <= threshold) return false;

		for (const LeafCandidate & candidate : candidatesPerTree[treeIndex])
		{
			const LeafRegion & leaf = leafRegions[treeIndex][candidate.leafRegionIndex];
			if (!intersectLeafWithRange(leaf, currentRange, candidateRange)) continue;
			if (!applyOneHotConstraintsToRange(candidateRange)) continue;

			currentRange = candidateRange;
			probabilityScore += candidate.score;
			break;
		}

		if (probabilityScore > threshold) return true;
		remainingUpperBound -= bestTreeScore[treeIndex];
	}

	return false;
}

std::vector<std::vector<double>> RandomForest::getHyperplanes()
{
	// Collect all possible hyperplanes for all features and add them in a structure
	std::vector<std::set<double>> hyperplaneLevelsTemp = std::vector<std::set<double>>(params->nbFeatures);
	for (int t = 0; t < params->nbTrees; t++)
		for (int i = 0; i < (int)trees[t].size() ; i++)
			if (trees[t][i].nodeType == Node::NODE_INTERNAL)
				hyperplaneLevelsTemp[trees[t][i].splitFeature].insert(trees[t][i].splitValue);

	if (params->hasOneHotGroups)
		for (const std::vector<int> & group : params->oneHotGroups)
			for (int feature : group)
				hyperplaneLevelsTemp[feature].insert(0.5);

	// For each feature, add a finite upper sentinel above the largest split threshold.
	std::vector<std::vector<double>> myHyperplanes(params->nbFeatures);
	for (int k = 0; k < params->nbFeatures; k++)
	{
		myHyperplanes[k] = std::vector<double>(hyperplaneLevelsTemp[k].begin(), hyperplaneLevelsTemp[k].end());
		double upperSentinel = 1.0;
		if (!myHyperplanes[k].empty())
			upperSentinel = myHyperplanes[k].back() + 1.0;
		myHyperplanes[k].push_back(upperSentinel);
	}
	return myHyperplanes;
}

RandomForest::RandomForest(Params * params, std::ifstream & inputFile) : params(params)
{
	// Reading the input file
	std::string useless, readNodeType;
	int nbNodes;
	probClasses = std::vector <double>(params->nbClasses);
	trees = std::vector<std::vector<Node>>(params->nbTrees);
	for (int t = 0; t < params->nbTrees; t++)
	{
		while (std::getline(inputFile, useless)
			&& useless.find_first_not_of(" \t\r\n") == std::string::npos)
		{
		}
		if (!inputFile)
			throw std::string("ERROR: MISSING TREE HEADER IN RANDOM FOREST FILE");
		std::cout << "READING: " << useless << std::endl;

		std::string nbNodesLine;
		if (!std::getline(inputFile, nbNodesLine))
			throw std::string("ERROR: MISSING NB_NODES LINE IN RANDOM FOREST FILE");
		std::stringstream nbNodesStream(nbNodesLine);
		if (!(nbNodesStream >> useless >> nbNodes))
			throw std::string("ERROR: COULD NOT READ NB_NODES IN RANDOM FOREST FILE");

		trees[t] = std::vector<Node>(nbNodes);
		for (int i = 0; i < nbNodes; i++)
		{
			std::string nodeLine;
			while (std::getline(inputFile, nodeLine)
				&& nodeLine.find_first_not_of(" \t\r\n") == std::string::npos)
			{
			}
			if (!inputFile)
				throw std::string("ERROR: MISSING NODE LINE IN RANDOM FOREST FILE");

			std::stringstream nodeStream(nodeLine);
			nodeStream >> trees[t][i].nodeID;
			nodeStream >> readNodeType;
			if (readNodeType == "IN") trees[t][i].nodeType = Node::NODE_INTERNAL;
			else if (readNodeType == "LN") trees[t][i].nodeType = Node::NODE_LEAF;
			else throw std::string("ERROR: Node type non-recognized");
			nodeStream >> trees[t][i].leftChild;
			nodeStream >> trees[t][i].rightChild;
			nodeStream >> trees[t][i].splitFeature;
			nodeStream >> trees[t][i].splitValue;
			nodeStream >> trees[t][i].depth;
			nodeStream >> trees[t][i].classification;
			if (!nodeStream)
				throw std::string("ERROR: COULD NOT READ NODE IN RANDOM FOREST FILE");

			// On binary inputs all thresholds in [0, 1) define the same split.
			// Normalize before building the grid/certificates so obj 7 cannot
			// explore empty binary intervals such as (0, 0.5].
			Node & node = trees[t][i];
			if (params->objectiveFunction == 7 && node.nodeType == Node::NODE_INTERNAL
				&& (params->isBinaryFeature(node.splitFeature)
					|| params->featureToOneHotGroup[node.splitFeature] != -1)
				&& node.splitValue >= 0.0 && node.splitValue < 1.0)
				node.splitValue = 0.5;

			std::vector<double> parsedProbabilities;
			double prob;
			while ((int)parsedProbabilities.size() < params->nbClasses && nodeStream >> prob)
				parsedProbabilities.push_back(prob);

			if (parsedProbabilities.empty())
			{
				trees[t][i].probabilities.assign(params->nbClasses, 0.0);
				if (trees[t][i].nodeType == Node::NODE_LEAF)
				{
					if (trees[t][i].classification < 0 || trees[t][i].classification >= params->nbClasses)
						throw std::string("ERROR: LEAF WITHOUT PROBABILITIES HAS INVALID CLASSIFICATION");
					trees[t][i].probabilities[trees[t][i].classification] = 1.0;
				}
			}
			else if ((int)parsedProbabilities.size() != params->nbClasses)
				throw std::string("ERROR: NODE HAS AN INCOMPLETE PROBABILITY VECTOR");
			else
				trees[t][i].probabilities = parsedProbabilities;
		}
	}

	// Initializing other auxiliary structures
	leafRegions = std::vector<std::vector<LeafRegion>>(params->nbTrees);
	orderedHyperplanes = getHyperplanes();
	oneHotZeroMaxCell = std::vector<int>(params->nbFeatures, -1);
	oneHotOneMinCell = std::vector<int>(params->nbFeatures, INT_MAX);
	if (params->hasOneHotGroups)
		for (const std::vector<int> & group : params->oneHotGroups)
			for (int feature : group)
				for (int cellIndex = 0; cellIndex < (int)orderedHyperplanes[feature].size(); cellIndex++)
				{
					if (orderedHyperplanes[feature][cellIndex] <= 0.5)
						oneHotZeroMaxCell[feature] = cellIndex;
					else if (oneHotOneMinCell[feature] == INT_MAX)
						oneHotOneMinCell[feature] = cellIndex;
				}

	for (int k = 0; k < params->nbFeatures; k++)
		myLeaf.range.push_back({ 0, (int)orderedHyperplanes[k].size() - 1 });

	for (int t1 = 0; t1 < params->nbTrees; t1++)
		computeLeafRegions(t1, 0);
}
