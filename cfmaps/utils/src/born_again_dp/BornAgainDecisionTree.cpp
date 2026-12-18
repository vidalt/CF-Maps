#include "BornAgainDecisionTree.h"

#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>

namespace
{
	const long double BYTES_PER_GIB = 1024.0L * 1024.0L * 1024.0L;
	const long double DEFAULT_EXACT_MEMORY_LIMIT_GIB = 60.0L;

	long double readExactMemoryLimitBytes()
	{
		const char * memoryLimitGb = std::getenv("BA_MAX_MEMORY_GB");
		if (memoryLimitGb != NULL && memoryLimitGb[0] != '\0')
		{
			char * endPointer = NULL;
			long double parsedLimit = std::strtold(memoryLimitGb, &endPointer);
			if (endPointer != memoryLimitGb && parsedLimit > 0.0L)
				return parsedLimit * BYTES_PER_GIB;
		}
		return DEFAULT_EXACT_MEMORY_LIMIT_GIB * BYTES_PER_GIB;
	}

	long double estimateGridCellCount(const std::vector<std::vector<double>> & hyperplanes)
	{
		long double count = 1.0L;
		for (const std::vector<double> & featureLevels : hyperplanes)
			count *= (long double)featureLevels.size();
		return count;
	}

	long double estimateRegionCount(const std::vector<std::vector<double>> & hyperplanes)
	{
		long double count = 1.0L;
		for (const std::vector<double> & featureLevels : hyperplanes)
		{
			const long double nbLevels = (long double)featureLevels.size();
			count *= nbLevels * (nbLevels + 1.0L) / 2.0L;
		}
		return count;
	}

	std::string memoryEstimateMessage(const std::string & stage, long double estimatedBytes, long double memoryLimitBytes)
	{
		return "ERROR: EXACT DP " + stage + " WOULD REQUIRE ABOUT "
			+ std::to_string((double)(estimatedBytes / BYTES_PER_GIB))
			+ " GiB, ABOVE THE "
			+ std::to_string((double)(memoryLimitBytes / BYTES_PER_GIB))
			+ " GiB LIMIT. USE -obj 4 OR -obj 5 FOR ADAPTIVE FAITHFUL PARTITIONING, OR RAISE BA_MAX_MEMORY_GB.";
	}

	std::string heuristicSplitStrategyName(int splitStrategy)
	{
		if (splitStrategy == 2) return "reachable_leaf_balance";
		return "forest_frequency";
	}

	void guardExactCellEnumeration(const std::vector<std::vector<double>> & hyperplanes, const std::string & stage)
	{
		const long double nbCells = estimateGridCellCount(hyperplanes);
		if (nbCells > (long double)std::numeric_limits<int>::max())
			throw std::string("ERROR: EXACT DP " + stage + " HAS MORE CELLS THAN THE 32-BIT INDEXING USED BY THIS IMPLEMENTATION. USE -obj 4 OR -obj 5.");

		const long double estimatedBytes = nbCells * (long double)sizeof(int);
		const long double memoryLimitBytes = readExactMemoryLimitBytes();
		if (estimatedBytes > memoryLimitBytes)
			throw memoryEstimateMessage(stage + " CELL TABLE", estimatedBytes, memoryLimitBytes);
	}

	void guardExactRegionMemory(const std::vector<std::vector<double>> & hyperplanes)
	{
		guardExactCellEnumeration(hyperplanes, "FILTERED GRID");

		const long double nbCells = estimateGridCellCount(hyperplanes);
		const long double nbRegions = estimateRegionCount(hyperplanes);
		const long double estimatedBytes =
			nbRegions * (long double)sizeof(unsigned int)
			+ nbCells * (long double)sizeof(std::vector<unsigned int>)
			+ nbCells * (long double)sizeof(int);
		const long double memoryLimitBytes = readExactMemoryLimitBytes();
		if (estimatedBytes > memoryLimitBytes)
			throw memoryEstimateMessage("REGION TABLE", estimatedBytes, memoryLimitBytes);
	}
}

void BornAgainDecisionTree::refreshFeatureStateHeuristic(int feature)
{
	if (bottomLeftCell[feature] == topRightCell[feature]) nonTrivialFeatures.erase(feature);
	else nonTrivialFeatures.insert(feature);
}

void BornAgainDecisionTree::setSampledCellValueHeuristic(int sampleIndex, int feature, int cellIndex)
{
	sampledCellsIndices[sampleIndex][feature] = (unsigned short int)cellIndex;
}

int BornAgainDecisionTree::classifyCellIndicesHeuristic(const std::vector<unsigned short int> & cellIndices) const
{
	std::vector<double> representativePoint(params->nbFeatures, 0.0);
	for (int feature = 0; feature < params->nbFeatures; feature++)
		representativePoint[feature] = orderedHyperplaneLevelsHeuristic[feature][cellIndices[feature]];
	return randomForest->majorityClass(representativePoint);
}

bool BornAgainDecisionTree::featureCanBeZeroHeuristic(int feature) const
{
	return oneHotZeroMaxCell[feature] >= 0
		&& (int)bottomLeftCell[feature] <= std::min<int>((int)topRightCell[feature], oneHotZeroMaxCell[feature]);
}

bool BornAgainDecisionTree::featureCanBeOneHeuristic(int feature) const
{
	return oneHotOneMinCell[feature] != INT_MAX
		&& std::max<int>((int)bottomLeftCell[feature], oneHotOneMinCell[feature]) <= (int)topRightCell[feature];
}

bool BornAgainDecisionTree::setFeatureToZeroHeuristic(int feature)
{
	if (!featureCanBeZeroHeuristic(feature)) return false;
	topRightCell[feature] = (unsigned short int)std::min<int>((int)topRightCell[feature], oneHotZeroMaxCell[feature]);
	refreshFeatureStateHeuristic(feature);
	return true;
}

bool BornAgainDecisionTree::setFeatureToOneHeuristic(int feature)
{
	if (!featureCanBeOneHeuristic(feature)) return false;
	bottomLeftCell[feature] = (unsigned short int)std::max<int>((int)bottomLeftCell[feature], oneHotOneMinCell[feature]);
	refreshFeatureStateHeuristic(feature);
	return true;
}

bool BornAgainDecisionTree::applyOneHotConstraintsHeuristic()
{
	if (!params->hasOneHotGroups) return true;

	for (const std::vector<int> & group : params->oneHotGroups)
	{
		int fixedFeatureToOne = -1;
		int nbFeaturesThatCanBeOne = 0;
		int lastFeatureThatCanBeOne = -1;
		for (int feature : group)
		{
			bool canBeZero = featureCanBeZeroHeuristic(feature);
			bool canBeOne = featureCanBeOneHeuristic(feature);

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

		if (fixedFeatureToOne != -1)
		{
			for (int feature : group)
				if (feature != fixedFeatureToOne && !setFeatureToZeroHeuristic(feature))
					return false;
		}
		else
		{
			if (nbFeaturesThatCanBeOne == 0) return false;
			if (nbFeaturesThatCanBeOne == 1 && !setFeatureToOneHeuristic(lastFeatureThatCanBeOne))
				return false;
		}
	}

	return true;
}

void BornAgainDecisionTree::rebuildOneHotStateHeuristic()
{
	if (!params->hasOneHotGroups) return;

	oneHotFeatureCanBeZeroCurrent.assign(params->nbFeatures, 0);
	oneHotFeatureCanBeOneCurrent.assign(params->nbFeatures, 0);
	oneHotZeroSampleTopCell.assign(params->nbFeatures, -1);
	oneHotOneSampleBottomCell.assign(params->nbFeatures, INT_MAX);
	oneHotGroupCanBeOneCountCurrent.assign((int)params->oneHotGroups.size(), 0);
	oneHotGroupForcedFeatureCurrent.assign((int)params->oneHotGroups.size(), -1);
	oneHotGroupCandidateOneFeaturesCurrent.assign((int)params->oneHotGroups.size(), std::vector<int>());

	for (int groupIndex = 0; groupIndex < (int)params->oneHotGroups.size(); groupIndex++)
	{
		const std::vector<int> & group = params->oneHotGroups[groupIndex];
		std::vector<int> & candidateFeatures = oneHotGroupCandidateOneFeaturesCurrent[groupIndex];
		candidateFeatures.reserve(group.size());
		for (int feature : group)
		{
			int zeroTop = std::min<int>((int)topRightCell[feature], oneHotZeroMaxCell[feature]);
			int oneBottom = std::max<int>((int)bottomLeftCell[feature], oneHotOneMinCell[feature]);
			bool canBeZero = oneHotZeroMaxCell[feature] >= 0 && (int)bottomLeftCell[feature] <= zeroTop;
			bool canBeOne = oneHotOneMinCell[feature] != INT_MAX && oneBottom <= (int)topRightCell[feature];

			oneHotFeatureCanBeZeroCurrent[feature] = canBeZero ? 1 : 0;
			oneHotFeatureCanBeOneCurrent[feature] = canBeOne ? 1 : 0;
			oneHotZeroSampleTopCell[feature] = zeroTop;
			oneHotOneSampleBottomCell[feature] = oneBottom;

			if (canBeOne)
			{
				oneHotGroupCanBeOneCountCurrent[groupIndex]++;
				candidateFeatures.push_back(feature);
			}
			if (!canBeZero && canBeOne)
				oneHotGroupForcedFeatureCurrent[groupIndex] = feature;
		}
	}
}

bool BornAgainDecisionTree::sampleOneHotGroupHeuristic(int groupIndex, int sampleIndex)
{
	const std::vector<int> & group = params->oneHotGroups[groupIndex];
	const std::vector<int> & candidateFeaturesForOne = oneHotGroupCandidateOneFeaturesCurrent[groupIndex];
	int chosenFeatureForOne = oneHotGroupForcedFeatureCurrent[groupIndex];

	if (chosenFeatureForOne == -1)
	{
		if (candidateFeaturesForOne.empty()) return false;
		std::uniform_int_distribution<int> distribution(0, (int)candidateFeaturesForOne.size() - 1);
		chosenFeatureForOne = candidateFeaturesForOne[distribution(params->generator)];
	}

	for (int feature : group)
	{
		int cellLow;
		int cellUp;
		if (feature == chosenFeatureForOne)
		{
			cellLow = oneHotOneSampleBottomCell[feature];
			cellUp = (int)topRightCell[feature];
		}
		else
		{
			cellLow = (int)bottomLeftCell[feature];
			cellUp = oneHotZeroSampleTopCell[feature];
		}

		if (cellLow > cellUp) return false;
		std::uniform_int_distribution<int> distribution(cellLow, cellUp);
		setSampledCellValueHeuristic(sampleIndex, feature, distribution(params->generator));
	}

	return true;
}

void BornAgainDecisionTree::sampleCellsHeuristic(unsigned int nbCells)
{
	for (unsigned int s = 0; s < nbCells; s++)
	{
		for (int feature : heuristicIndependentFeatures)
		{
			std::uniform_int_distribution<int> distribution((int)bottomLeftCell[feature], (int)topRightCell[feature]);
			setSampledCellValueHeuristic((int)s, feature, distribution(params->generator));
		}

		for (int groupIndex = 0; groupIndex < (int)params->oneHotGroups.size(); groupIndex++)
			if (!sampleOneHotGroupHeuristic(groupIndex, (int)s))
				throw std::string("ERROR: INFEASIBLE ONE-HOT REGION ENCOUNTERED IN HEURISTIC MODE");
	}
}

void BornAgainDecisionTree::loadTrainingDataHeuristic()
{
	heuristicTrainingCellIndices.clear();
	heuristicTrainingClasses.clear();
	heuristicRootTrainingSampleIndices.clear();
	useTrainingDataHeuristic = false;

	if (params->trainingDataCsvPath.empty()) return;

	std::ifstream inputTrainingFile(params->trainingDataCsvPath.c_str());
	if (!inputTrainingFile.is_open())
		throw std::string("ERROR: IMPOSSIBLE TO READ TRAINING CSV FROM: " + params->trainingDataCsvPath);

	std::string line;
	if (!std::getline(inputTrainingFile, line)) return; // Skip header row

	while (std::getline(inputTrainingFile, line))
	{
		if (line.empty()) continue;

		std::stringstream lineStream(line);
		std::string token;
		std::vector<double> pointCoords(params->nbFeatures, 0.0);
		int feature = 0;
		bool rowLooksNumeric = true;

		while (feature < params->nbFeatures && std::getline(lineStream, token, ','))
		{
			const char * tokenChars = token.c_str();
			char * endPointer = NULL;
			double value = std::strtod(tokenChars, &endPointer);
			while (*endPointer != '\0' && std::isspace((unsigned char)*endPointer) != 0)
				endPointer++;
			if (endPointer == tokenChars || *endPointer != '\0')
			{
				rowLooksNumeric = false;
				break;
			}
			pointCoords[feature] = value;
			feature++;
		}

		if (!rowLooksNumeric) continue;
		if (feature != params->nbFeatures)
			throw std::string("ERROR: TRAINING CSV ROW HAS AN UNEXPECTED NUMBER OF FEATURE VALUES");

		std::vector<unsigned short int> pointCellIndices(params->nbFeatures, 0);
		for (int k = 0; k < params->nbFeatures; k++)
		{
			std::vector<double>::const_iterator it = std::lower_bound(
				orderedHyperplaneLevelsHeuristic[k].cbegin(),
				orderedHyperplaneLevelsHeuristic[k].cend(),
				pointCoords[k]
			);
			if (it == orderedHyperplaneLevelsHeuristic[k].cend())
				pointCellIndices[k] = (unsigned short int)orderedHyperplaneLevelsHeuristic[k].size() - 1;
			else
				pointCellIndices[k] = (unsigned short int)std::distance(orderedHyperplaneLevelsHeuristic[k].cbegin(), it);
		}

		heuristicTrainingCellIndices.push_back(pointCellIndices);
		heuristicTrainingClasses.push_back((unsigned short int)randomForest->majorityClass(pointCoords));
	}

	heuristicRootTrainingSampleIndices.reserve(heuristicTrainingClasses.size());
	for (int i = 0; i < (int)heuristicTrainingClasses.size(); i++)
		heuristicRootTrainingSampleIndices.push_back(i);

	useTrainingDataHeuristic = !heuristicRootTrainingSampleIndices.empty();
	if (useTrainingDataHeuristic)
		std::cout << "----- HEURISTIC TRAINING SAMPLES LOADED:            " << heuristicRootTrainingSampleIndices.size() << std::endl;
}

std::vector<int> BornAgainDecisionTree::filterSampleIndicesForCurrentRegionHeuristic(
	const std::vector<std::vector<unsigned short int>> & sampleCellIndices,
	const std::vector<int> & candidateSampleIndices,
	const std::vector<int> & changedFeatures) const
{
	if (changedFeatures.empty()) return candidateSampleIndices;

	std::vector<int> filteredSampleIndices;
	filteredSampleIndices.reserve(candidateSampleIndices.size());
	for (int sampleIndex : candidateSampleIndices)
	{
		bool belongsToCurrentRegion = true;
		for (int feature : changedFeatures)
			if (sampleCellIndices[sampleIndex][feature] < bottomLeftCell[feature]
				|| sampleCellIndices[sampleIndex][feature] > topRightCell[feature])
			{
				belongsToCurrentRegion = false;
				break;
			}
		if (belongsToCurrentRegion)
			filteredSampleIndices.push_back(sampleIndex);
	}
	return filteredSampleIndices;
}

std::vector<int> BornAgainDecisionTree::filterTrainingSamplesForCurrentRegionHeuristic(
	const std::vector<int> & candidateSampleIndices,
	const std::vector<int> & changedFeatures) const
{
	return filterSampleIndicesForCurrentRegionHeuristic(
		heuristicTrainingCellIndices,
		candidateSampleIndices,
		changedFeatures
	);
}

bool BornAgainDecisionTree::findForestSplitHeuristic(
	const std::vector<unsigned short int> & low,
	const std::vector<unsigned short int> & high,
	int & bestSplitFeature,
	unsigned short int & bestSplitLevel) const
{
	bestSplitFeature = -1;
	bestSplitLevel = 10000;

	for (int feature = 0; feature < params->nbFeatures; feature++)
		if (low[feature] > high[feature])
			return false;

	std::vector<std::vector<int>> splitFrequency = heuristicSplitThresholdTemplate;
	std::vector<std::vector<int>> leftReachableLeaves = heuristicSplitThresholdTemplate;
	std::vector<std::vector<int>> rightReachableLeaves = heuristicSplitThresholdTemplate;
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		std::fill(splitFrequency[feature].begin(), splitFrequency[feature].end(), 0);
		std::fill(leftReachableLeaves[feature].begin(), leftReachableLeaves[feature].end(), 0);
		std::fill(rightReachableLeaves[feature].begin(), rightReachableLeaves[feature].end(), 0);
	}

	for (int treeIndex = 0; treeIndex < params->nbTrees; treeIndex++)
	{
		std::function<int(int)> visitNode = [&](int nodeIndex) -> int
		{
			const Node & node = randomForest->trees[treeIndex][nodeIndex];
			if (node.nodeType == Node::NODE_LEAF)
				return 1;

			const int feature = node.splitFeature;
			const int splitIndex = heuristicKPathNodeSplitIndex[treeIndex][nodeIndex];
			if (splitIndex < 0)
			{
				int leftLeaves = visitNode(node.leftChild);
				int rightLeaves = visitNode(node.rightChild);
				return leftLeaves + rightLeaves;
			}

			if ((int)high[feature] <= splitIndex)
				return visitNode(node.leftChild);
			if ((int)low[feature] > splitIndex)
				return visitNode(node.rightChild);

			int leftLeaves = visitNode(node.leftChild);
			int rightLeaves = visitNode(node.rightChild);
			if (feature < (int)splitFrequency.size()
				&& splitIndex >= 0
				&& splitIndex < (int)splitFrequency[feature].size())
			{
				splitFrequency[feature][splitIndex]++;
				leftReachableLeaves[feature][splitIndex] += leftLeaves;
				rightReachableLeaves[feature][splitIndex] += rightLeaves;
			}
			return leftLeaves + rightLeaves;
		};

		visitNode(0);
	}

	int bestFrequency = -1;
	int bestLeafImbalance = INT_MAX;
	int bestLeafBalance = -1;
	int bestGeometricBalance = -1;
	int bestWidth = -1;

	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		if (low[feature] >= high[feature]) continue;
		for (int level = (int)low[feature]; level < (int)high[feature]; level++)
		{
			if (feature >= (int)splitFrequency.size()
				|| level >= (int)splitFrequency[feature].size()
				|| splitFrequency[feature][level] <= 0)
				continue;

			unsigned short int splitLevel = (unsigned short int)level;
			if (!splitBranchIsFeasibleHeuristic(feature, low[feature], splitLevel)
				|| !splitBranchIsFeasibleHeuristic(feature, splitLevel + 1, high[feature]))
				continue;

			int leftLeaves = leftReachableLeaves[feature][level];
			int rightLeaves = rightReachableLeaves[feature][level];
			if (leftLeaves <= 0 || rightLeaves <= 0) continue;

			int frequency = splitFrequency[feature][level];
			int leafImbalance = std::abs(leftLeaves - rightLeaves);
			int leafBalance = std::min(leftLeaves, rightLeaves);
			int leftWidth = level - (int)low[feature] + 1;
			int rightWidth = (int)high[feature] - level;
			int geometricBalance = std::min(leftWidth, rightWidth);
			int width = leftWidth + rightWidth;

			bool isBetter = false;
			if (heuristicSplitStrategy == SPLIT_REACHABLE_LEAF_BALANCE)
			{
				isBetter =
					leafImbalance < bestLeafImbalance
					|| (leafImbalance == bestLeafImbalance && leafBalance > bestLeafBalance)
					|| (leafImbalance == bestLeafImbalance && leafBalance == bestLeafBalance && frequency > bestFrequency)
					|| (leafImbalance == bestLeafImbalance && leafBalance == bestLeafBalance && frequency == bestFrequency && geometricBalance > bestGeometricBalance)
					|| (leafImbalance == bestLeafImbalance && leafBalance == bestLeafBalance && frequency == bestFrequency && geometricBalance == bestGeometricBalance && width > bestWidth);
			}
			else
			{
				isBetter =
					frequency > bestFrequency
					|| (frequency == bestFrequency && leafImbalance < bestLeafImbalance)
					|| (frequency == bestFrequency && leafImbalance == bestLeafImbalance && leafBalance > bestLeafBalance)
					|| (frequency == bestFrequency && leafImbalance == bestLeafImbalance && leafBalance == bestLeafBalance && geometricBalance > bestGeometricBalance)
					|| (frequency == bestFrequency && leafImbalance == bestLeafImbalance && leafBalance == bestLeafBalance && geometricBalance == bestGeometricBalance && width > bestWidth);
			}
			if (isBetter)
			{
				bestFrequency = frequency;
				bestLeafImbalance = leafImbalance;
				bestLeafBalance = leafBalance;
				bestGeometricBalance = geometricBalance;
				bestWidth = width;
				bestSplitFeature = feature;
				bestSplitLevel = splitLevel;
			}
		}
	}

	return bestSplitFeature != -1;
}

bool BornAgainDecisionTree::findFallbackSplitHeuristic(
	int & bestSplitFeature,
	unsigned short int & bestSplitLevel) const
{
	bestSplitFeature = -1;
	bestSplitLevel = 10000;
	int bestBalance = -1;
	int bestWidth = -1;

	for (int k : nonTrivialFeatures)
	{
		if (bottomLeftCell[k] >= topRightCell[k]) continue;
		bool splitDependsOnOneHot = params->hasOneHotGroups
			&& params->featureToOneHotGroup[k] != -1;

		for (int l = (int)bottomLeftCell[k]; l < (int)topRightCell[k]; l++)
		{
			unsigned short int attributeValue = (unsigned short int)l;
			if (splitDependsOnOneHot
				&& (!splitBranchIsFeasibleHeuristic(k, bottomLeftCell[k], attributeValue)
					|| !splitBranchIsFeasibleHeuristic(k, attributeValue + 1, topRightCell[k])))
				continue;

			int leftWidth = l - (int)bottomLeftCell[k] + 1;
			int rightWidth = (int)topRightCell[k] - l;
			int balance = std::min(leftWidth, rightWidth);
			int width = leftWidth + rightWidth;
			if (balance > bestBalance || (balance == bestBalance && width > bestWidth))
			{
				bestBalance = balance;
				bestWidth = width;
				bestSplitFeature = k;
				bestSplitLevel = attributeValue;
			}
		}
	}

	return bestSplitFeature != -1;
}

int BornAgainDecisionTree::certifyCurrentRegionKPathHeuristic(
	int & suggestedSplitFeature,
	unsigned short int & suggestedSplitLevel) const
{
	suggestedSplitFeature = -1;
	suggestedSplitLevel = 10000;
	if (params->nbClasses < 2) return -1;

	auto classifyCell = [&](const std::vector<unsigned short int> & low) -> int
	{
		std::vector<double> representativePoint(params->nbFeatures, 0.0);
		for (int feature = 0; feature < params->nbFeatures; feature++)
			representativePoint[feature] = orderedHyperplaneLevelsHeuristic[feature][low[feature]];
		return randomForest->majorityClass(representativePoint);
	};

	auto intervalCertificate = [&](const std::vector<unsigned short int> & low,
		const std::vector<unsigned short int> & high) -> int
	{
		std::vector<std::vector<double>> lowerPairMargin(
			params->nbClasses,
			std::vector<double>(params->nbClasses, 0.0));

		for (int treeIndex = 0; treeIndex < params->nbTrees; treeIndex++)
		{
			bool foundOverlappingLeaf = false;
			std::vector<std::vector<double>> treeLowerPairMargin(
				params->nbClasses,
				std::vector<double>(params->nbClasses, 1.e100));

			std::function<void(int)> visitNode = [&](int nodeIndex)
			{
				const Node & node = randomForest->trees[treeIndex][nodeIndex];
				if (node.nodeType == Node::NODE_LEAF)
				{
					for (int candidate = 0; candidate < params->nbClasses; candidate++)
						for (int competitor = 0; competitor < params->nbClasses; competitor++)
							if (candidate != competitor)
							{
								const double margin =
									node.probabilities[candidate] - node.probabilities[competitor];
								if (margin < treeLowerPairMargin[candidate][competitor])
									treeLowerPairMargin[candidate][competitor] = margin;
							}
					foundOverlappingLeaf = true;
					return;
				}

				const int feature = node.splitFeature;
				const int splitIndex = heuristicKPathNodeSplitIndex[treeIndex][nodeIndex];
				if (splitIndex < 0)
				{
					visitNode(node.leftChild);
					visitNode(node.rightChild);
				}
				else if ((int)high[feature] <= splitIndex)
					visitNode(node.leftChild);
				else if ((int)low[feature] > splitIndex)
					visitNode(node.rightChild);
				else
				{
					visitNode(node.leftChild);
					visitNode(node.rightChild);
				}
			};
			visitNode(0);

			if (!foundOverlappingLeaf) return -1;

			for (int candidate = 0; candidate < params->nbClasses; candidate++)
				for (int competitor = 0; competitor < params->nbClasses; competitor++)
					if (candidate != competitor)
						lowerPairMargin[candidate][competitor] +=
							treeLowerPairMargin[candidate][competitor];

			for (int candidate = 0; candidate < params->nbClasses; candidate++)
			{
				bool certified = true;
				for (int competitor = 0; competitor < params->nbClasses; competitor++)
					if (candidate != competitor)
					{
						const double lowerMargin =
							lowerPairMargin[candidate][competitor]
							+ heuristicKPathMinPairMarginSuffix[treeIndex + 1][candidate][competitor];
						// RandomForest::majorityClass selects the smallest class
						// index on a tie.
						if ((candidate < competitor && lowerMargin < 0.0)
							|| (candidate > competitor && lowerMargin <= 0.0))
						{
							certified = false;
							break;
						}
					}
				if (certified) return candidate;
			}
		}

		return -1;
	};

	const std::vector<unsigned short int> & low = bottomLeftCell;
	const std::vector<unsigned short int> & high = topRightCell;

	bool singleton = true;
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		if (low[feature] > high[feature]) return -1;
		if (low[feature] != high[feature])
			singleton = false;
	}
	if (singleton) return classifyCell(low);

	int certificate = intervalCertificate(low, high);
	if (certificate != -1) return certificate;

	findForestSplitHeuristic(low, high, suggestedSplitFeature, suggestedSplitLevel);
	return -1;
}

bool BornAgainDecisionTree::splitBranchIsFeasibleHeuristic(int splitFeature, unsigned short int newBottom, unsigned short int newTop) const
{
	if (newBottom > newTop) return false;
	if (!params->hasOneHotGroups) return true;
	int groupIndex = params->featureToOneHotGroup[splitFeature];
	if (groupIndex == -1) return true;

	bool newCanBeZero = oneHotZeroMaxCell[splitFeature] >= 0
		&& (int)newBottom <= std::min<int>((int)newTop, oneHotZeroMaxCell[splitFeature]);
	bool newCanBeOne = oneHotOneMinCell[splitFeature] != INT_MAX
		&& std::max<int>((int)newBottom, oneHotOneMinCell[splitFeature]) <= (int)newTop;
	if (!newCanBeZero && !newCanBeOne) return false;

	int nbFeaturesThatCanBeOne = oneHotGroupCanBeOneCountCurrent[groupIndex]
		- (int)oneHotFeatureCanBeOneCurrent[splitFeature]
		+ (int)newCanBeOne;
	if (nbFeaturesThatCanBeOne <= 0) return false;

	int forcedFeatureToOne = oneHotGroupForcedFeatureCurrent[groupIndex];
	if (forcedFeatureToOne != -1 && forcedFeatureToOne != splitFeature && !newCanBeZero && newCanBeOne)
		return false;

	return true;
}

std::vector<bool> BornAgainDecisionTree::getUsedFeaturesInForest() const
{
	std::vector<bool> featureUsedInForest(params->nbFeatures, false);
	for (const std::vector<Node> & tree : randomForest->trees)
		for (const Node & node : tree)
			if (node.nodeType == Node::NODE_INTERNAL)
				featureUsedInForest[node.splitFeature] = true;
	return featureUsedInForest;
}

long double BornAgainDecisionTree::computeTypedFeasibleCellUpperBound(const std::vector<std::vector<double>> & hyperplanes, const std::vector<bool> & featureUsedInForest) const
{
	long double count = 1.0L;
	if (!params->hasFeatureTypes && !params->hasOneHotGroups)
	{
		for (int feature = 0; feature < params->nbFeatures; feature++)
			count *= (long double)hyperplanes[feature].size();
		return count;
	}

	std::vector<bool> oneHotGroupProcessed(params->oneHotGroups.size(), false);
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		int oneHotGroup = params->featureToOneHotGroup[feature];
		if (oneHotGroup != -1)
		{
			if (!oneHotGroupProcessed[oneHotGroup])
			{
				oneHotGroupProcessed[oneHotGroup] = true;
				int usedFeaturesInGroup = 0;
				for (int groupFeature : params->oneHotGroups[oneHotGroup])
					if (featureUsedInForest[groupFeature])
						usedFeaturesInGroup++;
				int groupStates = usedFeaturesInGroup;
				if (usedFeaturesInGroup < (int)params->oneHotGroups[oneHotGroup].size())
					groupStates++;
				if (groupStates == 0) groupStates = 1;
				count *= (long double)groupStates;
			}
		}
		else if (params->isBinaryFeature(feature))
			count *= featureUsedInForest[feature] ? 2.0L : 1.0L;
		else
			count *= (long double)hyperplanes[feature].size();
	}

	return count;
}

unsigned int BornAgainDecisionTree::dynamicProgrammingOptimizeDepth(int indexBottom, int indexTop)
{
	iterationsDP++;
	if (indexBottom == indexTop) return 0;

	int hash = fspaceFinal.keyToHash(indexBottom, indexTop);
	if (regions[indexBottom][hash] != UINT_MAX) return regions[indexBottom][hash];

	unsigned int bestLB = 0;
	unsigned int bestUB = UINT_MAX;
	for (int k = 0; k < params->nbFeatures && bestLB < bestUB; k++)
	{
		const int codeBookValue = fspaceFinal.codeBook[k];
		const int rangeLow = fspaceFinal.keyToCell(indexBottom, k);
		const int rangeUp = fspaceFinal.keyToCell(indexTop, k);
		int tempRangeLow = rangeLow;
		int tempRangeUp = rangeUp;
		while (tempRangeLow < tempRangeUp && bestLB < bestUB)
		{
			int l = (tempRangeLow+tempRangeUp) / 2;
			unsigned int leftResult = dynamicProgrammingOptimizeDepth(indexBottom, indexTop + codeBookValue * (l - rangeUp)); // Index of the new corner: z^R + e_j(l-z^R_j)
			if (leftResult > bestLB) bestLB = leftResult;

			// Small code optimization: We can stop this recursion earlier for large values of leftResult
			if (1 + leftResult >= bestUB) 
				tempRangeUp = l;
			else
			{
				unsigned int rightResult = dynamicProgrammingOptimizeDepth(indexBottom + codeBookValue * (l + 1 - rangeLow), indexTop); // Index of the new corner: z^L + e_j(l+1-z^L_j)
				if (leftResult == 0 && rightResult == 0) // Base case has been attained
				{
					if (fspaceFinal.cells[indexBottom] == fspaceFinal.cells[indexTop])
					{
						regions[indexBottom][hash] = 0;
						regionsMemorizedDP++;
						return 0;
					}
					else
					{
						regions[indexBottom][hash] = 1;
						regionsMemorizedDP++;
						return 1;
					}
				}
				if (rightResult > bestLB)     bestLB = rightResult;
				if (1 + rightResult < bestUB) bestUB = 1 + std::max<unsigned int>(leftResult, rightResult);
				if (1 + leftResult  >= bestUB) tempRangeUp = l; // Left result will only increase to the right (Theorem 4)
				if (1 + rightResult >= bestUB) tempRangeLow = l + 1; // Right result will only increase to the left (Theorem 4)
			}
		}
	}
	regions[indexBottom][hash] = bestUB;
	regionsMemorizedDP++;
	return bestUB;
}

unsigned int BornAgainDecisionTree::dynamicProgrammingOptimizeNbSplits(int indexBottom, int indexTop)
{
	iterationsDP++;
	if (indexBottom == indexTop) return 0;

	int hash = fspaceFinal.keyToHash(indexBottom, indexTop);
	if (regions[indexBottom][hash] != UINT_MAX) return regions[indexBottom][hash];

	unsigned int bestLB = 0;
	unsigned int bestUB = UINT_MAX;
	for (int k = 0; k < params->nbFeatures && bestLB < bestUB; k++)
	{
		const int codeBookValue = fspaceFinal.codeBook[k];
		const int rangeLow = fspaceFinal.keyToCell(indexBottom, k);
		const int rangeUp = fspaceFinal.keyToCell(indexTop, k);
		for (int l = rangeLow ; l < rangeUp && bestLB < bestUB; l++)
		{
			unsigned int leftResult = dynamicProgrammingOptimizeNbSplits(indexBottom, indexTop + codeBookValue * (l - rangeUp));          // Index of the new corner: z^R + e_j(l-z^R_j)
			unsigned int rightResult = dynamicProgrammingOptimizeNbSplits(indexBottom + codeBookValue * (l + 1 - rangeLow), indexTop);    // Index of the new corner: z^L + e_j(l+1-z^L_j)
			if (leftResult == 0 && rightResult == 0) // Base case has been attained
			{
				if (fspaceFinal.cells[indexBottom] == fspaceFinal.cells[indexTop])
				{
					regions[indexBottom][hash] = 0 ;
					regionsMemorizedDP++;
					return 0;
				}
				else
				{
					regions[indexBottom][hash] = 1 ;
					regionsMemorizedDP++;
					return 1;
				}
			}
			else
			{
				if (leftResult  > bestLB) bestLB = leftResult;
				if (rightResult > bestLB) bestLB = rightResult;
				if (1 + rightResult + leftResult < bestUB) bestUB = 1 + leftResult + rightResult;
			}
		}
	}
	regions[indexBottom][hash] = bestUB ;
	regionsMemorizedDP++;
	return bestUB;
}

unsigned int BornAgainDecisionTree::dynamicProgrammingOptimizeDepthThenNbSplits(int indexBottom, int indexTop)
{
	iterationsDP++;
	if (indexBottom == indexTop) return 0;

	int hash = fspaceFinal.keyToHash(indexBottom, indexTop);
	if (regions[indexBottom][hash] != UINT_MAX) return regions[indexBottom][hash];

	unsigned int bestLB = 0;
	unsigned int bestUB = UINT_MAX;
	for (int k = 0; k < params->nbFeatures && bestLB < bestUB; k++)
	{
		const int codeBookValue = fspaceFinal.codeBook[k];
		const int rangeLow = fspaceFinal.keyToCell(indexBottom, k);
		const int rangeUp = fspaceFinal.keyToCell(indexTop, k);
		for (int l = rangeLow; l < rangeUp && bestLB < bestUB; l++)
		{
			unsigned int leftResult = dynamicProgrammingOptimizeDepthThenNbSplits(indexBottom, indexTop + codeBookValue * (l - rangeUp));          // Index of the new corner: z^R + e_j(l-z^R_j)
			unsigned int rightResult = dynamicProgrammingOptimizeDepthThenNbSplits(indexBottom + codeBookValue * (l + 1 - rangeLow), indexTop);    // Index of the new corner: z^L + e_j(l+1-z^L_j)
			if (leftResult == 0 && rightResult == 0) // Base case has been attained
			{
				if (fspaceFinal.cells[indexBottom] == fspaceFinal.cells[indexTop])
				{
					regions[indexBottom][hash] = 0 ;
					regionsMemorizedDP++;
					return 0;
				}
				else
				{
					regions[indexBottom][hash] = BIG_M + 1;
					regionsMemorizedDP++;
					return BIG_M + 1;
				}
			}
			else
			{
				if (leftResult > bestLB)  bestLB = leftResult;
				if (rightResult > bestLB) bestLB = rightResult;
				unsigned int newResult = BIG_M + 1 + BIG_M * std::max<unsigned int>(leftResult/BIG_M,rightResult/BIG_M) + leftResult % BIG_M + rightResult % BIG_M;
				if (newResult < bestUB) bestUB = newResult;
			}
		}
	}
	regions[indexBottom][hash] = bestUB;
	regionsMemorizedDP++;
	return bestUB;
}

int BornAgainDecisionTree::collectResultDP(int indexBottom, int indexTop, unsigned int optValue, unsigned int currentDepth)
{
	if (optValue == 0) 
	{
		finalLeaves++;
		if (currentDepth > finalDepth) finalDepth = currentDepth;
		rebornTree.push_back(Node());
		int nodeID = (int)rebornTree.size()-1;
		rebornTree[nodeID].nodeType = Node::NODE_LEAF;
		rebornTree[nodeID].splitFeature = -1;
		rebornTree[nodeID].splitValue = -1;
		rebornTree[nodeID].classification = fspaceFinal.cells[indexBottom];
		rebornTree[nodeID].nodeID = nodeID;
		rebornTree[nodeID].depth = currentDepth;
		return nodeID;
	}
	else
	{
		// Verify which pair of subproblems was used and calling recursion on each subproblem
		for (int k = 0; k < params->nbFeatures ; k++)
		{
			const int codeBookValue = fspaceFinal.codeBook[k];
			const int rangeLow = fspaceFinal.keyToCell(indexBottom, k);
			const int rangeUp = fspaceFinal.keyToCell(indexTop, k);
			for (int l = rangeLow; l < rangeUp ; l++)
			{
				unsigned int leftResult;
				int indexTopLeft = indexTop + codeBookValue * (l - rangeUp);
				int hash1 = fspaceFinal.keyToHash(indexBottom, indexTopLeft);
				if (indexBottom == indexTopLeft) leftResult = 0; 
				else leftResult = regions[indexBottom][hash1];

				unsigned int rightResult;
				int indexBottomRight = indexBottom + codeBookValue * (l + 1 - rangeLow);
				int hash2 = fspaceFinal.keyToHash(indexBottomRight, indexTop);
				if (indexBottomRight == indexTop) rightResult = 0; 
				else rightResult = regions[indexBottomRight][hash2];

				// Found the optimal split used by the DP
				if (leftResult != UINT_MAX && rightResult != UINT_MAX &&
				   ((params->objectiveFunction == 0 && 1 + std::max<unsigned int>(leftResult, rightResult) == optValue) || 
					(params->objectiveFunction == 1 && 1 + leftResult + rightResult == optValue) ||
					(params->objectiveFunction == 2 && BIG_M + 1 + BIG_M * std::max<unsigned int>(leftResult/BIG_M,rightResult/BIG_M) + leftResult%BIG_M + rightResult%BIG_M == optValue)))
				{
					finalSplits++;
					rebornTree.push_back(Node());
					int nodeID = (int)rebornTree.size() - 1;
					rebornTree[nodeID].nodeType = Node::NODE_INTERNAL;
					rebornTree[nodeID].splitFeature = k;
					rebornTree[nodeID].splitValue = fspaceFinal.orderedHyperplaneLevels[k][l];
					rebornTree[nodeID].nodeID = nodeID;
					int myLeftID =  collectResultDP(indexBottom, indexTopLeft, leftResult, currentDepth + 1);
					int myRightID = collectResultDP(indexBottomRight, indexTop, rightResult, currentDepth + 1);
					rebornTree[nodeID].leftChild = myLeftID;
					rebornTree[nodeID].rightChild = myRightID;
					rebornTree[nodeID].depth = currentDepth;
					return nodeID;
				}
			}
		}
		// Just for safety: This point is never attained since the optimal result is found from one of the subproblems
		throw std::string("Error extraction DP results");
	}
}

void BornAgainDecisionTree::buildOptimal()
{
	iterationsDP = 0;
	regionsMemorizedDP = 0;
	finalSplits = 0;
	finalLeaves = 0;
	finalDepth = 0;

	// Initialize the cells structures and keep useful hyperplanes
	std::vector<std::vector<double>> originalHyperplanes = randomForest->getHyperplanes();
	std::vector<bool> featureUsedInForest = getUsedFeaturesInForest();
	guardExactCellEnumeration(originalHyperplanes, "ORIGINAL GRID");
	fspaceOriginal.initializeCells(originalHyperplanes,false);
	std::vector<std::vector<double>> filteredHyperplanes = fspaceOriginal.exportUsefulHyperplanes();
	guardExactRegionMemory(filteredHyperplanes);
	fspaceFinal.initializeCells(filteredHyperplanes,true);
	originalGridCellsReported = (long double)fspaceOriginal.nbCells;
	originalFeasibleCellUpperBoundReported = computeTypedFeasibleCellUpperBound(originalHyperplanes, featureUsedInForest);
	filteredGridCellsReported = (long double)fspaceFinal.nbCells;
	filteredFeasibleCellUpperBoundReported = computeTypedFeasibleCellUpperBound(fspaceFinal.orderedHyperplaneLevels, featureUsedInForest);
	
	// Initialize the memory to store the DP results on the regions
	regions = std::vector<std::vector<unsigned int>>(fspaceFinal.nbCells);
	for (int index = 0; index < fspaceFinal.nbCells; index++)
		regions[index] = std::vector<unsigned int>(fspaceFinal.keyToHash(index,fspaceFinal.nbCells-1)+1,UINT_MAX);

	// Launch DP algorithm
	// std::cout << "----- START OF OPTIMIZATION " << std::endl;
	if (params->objectiveFunction == 0)      finalObjective = dynamicProgrammingOptimizeDepth(0, (int)fspaceFinal.nbCells - 1);
	else if (params->objectiveFunction == 1) finalObjective = dynamicProgrammingOptimizeNbSplits(0, (int)fspaceFinal.nbCells - 1);
	else if (params->objectiveFunction == 2) finalObjective = dynamicProgrammingOptimizeDepthThenNbSplits(0, (int)fspaceFinal.nbCells - 1);
	else throw std::string("NON RECOGNIZED OBJECTIVE");

	// Collect the final solution
	collectResultDP(0, (int)fspaceFinal.nbCells - 1, finalObjective, 0);
}

void BornAgainDecisionTree::displayRunStatistics()
{
	std::vector<std::string> objectives = {"Depth","NbLeaves","Depth then NbLeaves","NbLeaves then Depth","Heuristic","TrainingDataHeuristic","FullWorstCasePruned","CappedCertifiedInnerApproximation"};
	std::cout << "----- OPTIMAL SOLUTION FOUND                      " << std::endl;
	std::cout << "----- OBJECTIVE:                                  " << objectives[params->objectiveFunction] << std::endl;
	std::cout << "----- CPU TIME(s):                                " << (double)(params->stopTime - params->startTime) / (double)CLOCKS_PER_SEC << std::endl;
	std::cout << "----- ORIGINAL GRID CELLS:                        " << (double)originalGridCellsReported << std::endl;
	std::cout << "----- ORIGINAL FEASIBLE CELL UPPER BOUND:         " << (double)originalFeasibleCellUpperBoundReported << std::endl;
	std::cout << "----- FILTERED GRID CELLS:                        " << (double)filteredGridCellsReported << std::endl;
	std::cout << "----- FILTERED FEASIBLE CELL UPPER BOUND:         " << (double)filteredFeasibleCellUpperBoundReported << std::endl;
	std::cout << "----- NB SUBPROBLEMS:                             " << (double)regionsMemorizedDP << std::endl;
	std::cout << "----- NB RECURSIVE CALLS:                         " << (double)iterationsDP << std::endl;
	std::cout << "----- BA TREE DEPTH:                              " << finalDepth << std::endl;
	std::cout << "----- BA TREE LEAVES:                             " << finalLeaves << std::endl;
	if (params->objectiveFunction == 4 || params->objectiveFunction == 5 || params->objectiveFunction == 7)
	{
		std::cout << "----- HEURISTIC LOWER-BOUND MAX FEATURES:         " << heuristicLowerBoundMaxFeatures << std::endl;
		std::cout << "----- HEURISTIC LOWER-BOUND CHECKS:               " << heuristicLowerBoundChecks << std::endl;
		std::cout << "----- HEURISTIC LOWER-BOUND IMPURITIES:           " << heuristicImpuritiesDetectedByLowerBound << std::endl;
		std::cout << "----- HEURISTIC SPLIT STRATEGY:                   " << heuristicSplitStrategyName(heuristicSplitStrategy) << std::endl;
		std::cout << "----- HEURISTIC K-PATH ENABLED:                   " << heuristicKPathEnabled << std::endl;
		std::cout << "----- HEURISTIC K-PATH CHECKS:                    " << heuristicKPathChecks << std::endl;
		std::cout << "----- HEURISTIC K-PATH CERTIFIED:                 " << heuristicKPathCertified << std::endl;
		std::cout << "----- HEURISTIC K-PATH REJECTED:                  " << heuristicKPathRejected << std::endl;
		std::cout << "----- HEURISTIC K-PATH NODES:                     " << heuristicKPathNodes << std::endl;
		std::cout << "----- HEURISTIC FOREST SPLITS:                    " << heuristicForestSplits << std::endl;
		std::cout << "----- HEURISTIC FALLBACK SPLITS:                  " << heuristicFallbackSplits << std::endl;
	}
}

void BornAgainDecisionTree::exportRunStatistics(std::string fileName)
{
	std::ofstream myfile;
	std::cout << "----- EXPORTING STATISTICS in " << fileName << std::endl;
	myfile.open(fileName.data());
	if (myfile.is_open())
	{
		myfile << params->datasetName << ",";
		myfile << params->ensembleMethod << ",";
		myfile << params->nbTrees << ",";
		myfile << params->nbFeatures << ",";
		myfile << params->nbClasses << ",";
		myfile << params->objectiveFunction << ",";
		myfile << finalDepth << ",";
		myfile << finalSplits << ",";
		myfile << finalLeaves << ",";
		myfile << 1 << ","; // Only one execution loop has been done
		myfile << (double)(params->stopTime - params->startTime) / (double)CLOCKS_PER_SEC << ",";
		myfile << (double)filteredGridCellsReported << ",";
		myfile << regionsMemorizedDP << ",";
		myfile << iterationsDP << ",";
		myfile << heuristicPreFilterChecks << ",";
		myfile << heuristicExactMipMaxFeatures << ",";
		myfile << heuristicExactMipSkippedBySize << ",";
			myfile << heuristicExactMipChecks << ",";
			myfile << heuristicImpuritiesDetectedByMip << ",";
			myfile << heuristicLowerBoundMaxFeatures << ",";
			myfile << heuristicLowerBoundChecks << ",";
			myfile << heuristicImpuritiesDetectedByLowerBound << ",";
			myfile << heuristicKPathEnabled << ",";
			myfile << heuristicKPathChecks << ",";
			myfile << heuristicKPathCertified << ",";
			myfile << heuristicKPathRejected << ",";
			myfile << heuristicKPathNodes << ",";
			myfile << heuristicSplitStrategy << ",";
			myfile << heuristicForestSplits << ",";
			myfile << heuristicFallbackSplits << std::endl;
		myfile.close();
	}
	else
		std::cout << "PROBLEM OPENING FILE " << fileName << std::endl;
}

void BornAgainDecisionTree::exportBATree(std::string fileName)
{
	std::ofstream myfile;
	std::cout << "----- EXPORTING BA TREE in " << fileName << std::endl;
	myfile.open(fileName.data());
	if (myfile.is_open())
	{
		myfile << "DATASET_NAME: " << params->datasetName << std::endl;
		myfile << "ENSEMBLE: BA" << std::endl;
		myfile << "NB_TREES: " << 1 << std::endl;
		myfile << "NB_FEATURES: " << params->nbFeatures << std::endl;
		myfile << "NB_CLASSES: " << params->nbClasses << std::endl;
		myfile << "MAX_TREE_DEPTH: " << finalDepth << std::endl;
		myfile.precision(std::numeric_limits<double>::max_digits10);
		myfile << "Format: node / node type(LN - leave node, IN - internal node) left child / right child / feature / threshold / node_depth / majority class (starts with index 0) / certified leaf flag" << std::endl;
		myfile << std::endl;
		myfile << "[TREE 0]" << std::endl;
		myfile << "NB_NODES: " << finalSplits+ finalLeaves << std::endl;

		for (int i = 0; i < (int)rebornTree.size(); i++)
		{
			if (rebornTree[i].nodeType == Node::NODE_INTERNAL)
				myfile << i << " IN " << rebornTree[i].leftChild << " " << rebornTree[i].rightChild << " " << rebornTree[i].splitFeature << " " << rebornTree[i].splitValue << " " << rebornTree[i].depth << " -1 0" << std::endl;
			else if (rebornTree[i].nodeType == Node::NODE_LEAF)
				myfile << i << " LN -1 -1 -1 -1 " << rebornTree[i].depth << " " << rebornTree[i].classification << " " << rebornTree[i].certified << std::endl;
			else throw std::string("Error: Unexpected node type");
		}
	}
	else
		std::cout << "PROBLEM OPENING FILE  " << fileName << std::endl;
}

int BornAgainDecisionTree::recursiveHelperHeuristic(
	unsigned int currentDepth,
	const std::vector<int> & trainingSampleIndices,
	const std::vector<int> & manufacturedSampleIndices)
{
	iterationsDP++;

	if (params->hasOneHotGroups)
		rebuildOneHotStateHeuristic();

	bool regionCertifiedPure = false;
	bool mustSplit = false;
	bool regionIsSingleton = nonTrivialFeatures.empty();
	int certifiedLeafClass = -1;
	int kPathSplitFeature = -1;
	unsigned short int kPathSplitLevel = 10000;
	int nbClassesRepresented = 0;
	std::vector<int> nbSamplesClass = std::vector<int>(params->nbClasses, 0);
	auto registerClass = [&](int sampleClass)
	{
		if (nbSamplesClass[sampleClass] == 0) nbClassesRepresented++;
		nbSamplesClass[sampleClass]++;
	};

	if (useTrainingDataHeuristic && !trainingSampleIndices.empty())
	{
		for (int sampleIndex : trainingSampleIndices)
			registerClass((int)heuristicTrainingClasses[sampleIndex]);
		if (nbClassesRepresented > 1)
			mustSplit = true;
	}

	for (int sampleIndex : manufacturedSampleIndices)
		registerClass((int)classSampledCells[sampleIndex]);
	if (nbClassesRepresented > 1)
		mustSplit = true;

	if (regionIsSingleton)
	{
		regionCertifiedPure = true;
		certifiedLeafClass = classifyCellIndicesHeuristic(bottomLeftCell);
	}
	else if (!mustSplit)
	{
		int candidateLeafClass = -1;
		for (int c = 0; c < params->nbClasses; c++)
			if (nbSamplesClass[c] > 0)
			{
				candidateLeafClass = c;
				break;
			}
		if (candidateLeafClass == -1)
			candidateLeafClass = classifyCellIndicesHeuristic(bottomLeftCell);

		if (heuristicLowerBoundMaxFeatures >= 0
			&& (int)nonTrivialFeatures.size() <= heuristicLowerBoundMaxFeatures)
		{
			for (int c = 0; c < params->nbClasses; c++)
			{
				if (c == candidateLeafClass) continue;
				heuristicLowerBoundChecks++;
				if (randomForest->existsPointWithClassLowerBound(bottomLeftCell, topRightCell, c))
				{
					heuristicImpuritiesDetectedByLowerBound++;
					mustSplit = true;
					break;
				}
			}
		}

			if (!mustSplit && heuristicKPathEnabled)
			{
				heuristicKPathChecks++;
				int kPathClass = certifyCurrentRegionKPathHeuristic(
					kPathSplitFeature,
					kPathSplitLevel);
				heuristicKPathNodes++;
				if (kPathClass >= 0 && kPathClass < params->nbClasses)
				{
					heuristicKPathCertified++;
					regionCertifiedPure = true;
					certifiedLeafClass = kPathClass;
			}
			else
				heuristicKPathRejected++;

			if (heuristicProgressInterval > 0
				&& heuristicKPathChecks % heuristicProgressInterval == 0)
			{
				double elapsed = (double)(clock() - params->startTime) / (double)CLOCKS_PER_SEC;
				std::cout << "----- HEURISTIC PROGRESS"
						<< " time(s): " << elapsed
						<< " calls: " << iterationsDP
						<< " leaves: " << finalLeaves
						<< " kpath_checks: " << heuristicKPathChecks
						<< " certified: " << heuristicKPathCertified
						<< " rejected: " << heuristicKPathRejected
						<< " kpath_nodes: " << heuristicKPathNodes
						<< std::endl;
				}
		}

	}

	if (regionCertifiedPure)
	{
		// CREATE A LEAF
		finalLeaves++;
		if (currentDepth > finalDepth) finalDepth = currentDepth;
		rebornTree.push_back(Node());
		int nodeID = (int)rebornTree.size() - 1;
		rebornTree[nodeID].nodeType = Node::NODE_LEAF;
		rebornTree[nodeID].splitFeature = -1;
		rebornTree[nodeID].splitValue = -1;
		int leafClass = certifiedLeafClass;
		if (leafClass == -1) leafClass = classifyCellIndicesHeuristic(bottomLeftCell);
		rebornTree[nodeID].classification = leafClass;
		rebornTree[nodeID].nodeID = nodeID;
		rebornTree[nodeID].depth = currentDepth;
		return nodeID;
	}
		else
		{
			// Otherwise split using the selected forest-structural heuristic.
			int bestSplitFeature = -1;
			unsigned short int bestSplitLevel = 10000;
			bool foundSplit = false;
		if (kPathSplitFeature != -1
			&& kPathSplitLevel >= bottomLeftCell[kPathSplitFeature]
			&& kPathSplitLevel < topRightCell[kPathSplitFeature]
			&& splitBranchIsFeasibleHeuristic(kPathSplitFeature, bottomLeftCell[kPathSplitFeature], kPathSplitLevel)
			&& splitBranchIsFeasibleHeuristic(kPathSplitFeature, kPathSplitLevel + 1, topRightCell[kPathSplitFeature]))
			{
				bestSplitFeature = kPathSplitFeature;
				bestSplitLevel = kPathSplitLevel;
				foundSplit = true;
			}
			if (!foundSplit)
				foundSplit = findForestSplitHeuristic(
					bottomLeftCell,
					topRightCell,
					bestSplitFeature,
					bestSplitLevel
				);
			if (foundSplit) heuristicForestSplits++;
			if (!foundSplit)
			{
				foundSplit = findFallbackSplitHeuristic(bestSplitFeature, bestSplitLevel);
			if (foundSplit) heuristicFallbackSplits++;
		}

		if (!foundSplit)
			throw std::string("ERROR: NO FEASIBLE HEURISTIC SPLIT FOUND WITH THE CURRENT ONE-HOT CONSTRAINTS");

		/* APPLY THE SPLIT AND PERFORM RECURSIVE CALLS */
		finalSplits++;
		rebornTree.push_back(Node());
		int nodeID = (int)rebornTree.size() - 1;
		rebornTree[nodeID].nodeType = Node::NODE_INTERNAL;
		rebornTree[nodeID].splitFeature = bestSplitFeature;
		rebornTree[nodeID].splitValue = orderedHyperplaneLevelsHeuristic[bestSplitFeature][bestSplitLevel];
		rebornTree[nodeID].nodeID = nodeID;

		std::vector<unsigned short int> bottomLeftBackup = bottomLeftCell;
		std::vector<unsigned short int> topRightBackup = topRightCell;
		std::set<int> nonTrivialFeaturesBackup = nonTrivialFeatures;

		topRightCell[bestSplitFeature] = bestSplitLevel;
		refreshFeatureStateHeuristic(bestSplitFeature);
		if (!applyOneHotConstraintsHeuristic())
			throw std::string("ERROR: LEFT CHILD BECAME INFEASIBLE AFTER APPLYING ONE-HOT CONSTRAINTS");
		std::vector<int> leftChangedFeatures;
		leftChangedFeatures.reserve(params->nbFeatures);
		for (int k = 0; k < params->nbFeatures; k++)
			if (bottomLeftCell[k] != bottomLeftBackup[k] || topRightCell[k] != topRightBackup[k])
				leftChangedFeatures.push_back(k);
		std::vector<int> leftTrainingSampleIndices = filterTrainingSamplesForCurrentRegionHeuristic(trainingSampleIndices, leftChangedFeatures);
		std::vector<int> leftManufacturedSampleIndices = filterSampleIndicesForCurrentRegionHeuristic(sampledCellsIndices, manufacturedSampleIndices, leftChangedFeatures);
		int myLeftID = recursiveHelperHeuristic(currentDepth + 1, leftTrainingSampleIndices, leftManufacturedSampleIndices);

		bottomLeftCell = bottomLeftBackup;
		topRightCell = topRightBackup;
		nonTrivialFeatures = nonTrivialFeaturesBackup;

		bottomLeftCell[bestSplitFeature] = bestSplitLevel + 1;
		refreshFeatureStateHeuristic(bestSplitFeature);
		if (!applyOneHotConstraintsHeuristic())
			throw std::string("ERROR: RIGHT CHILD BECAME INFEASIBLE AFTER APPLYING ONE-HOT CONSTRAINTS");
		std::vector<int> rightChangedFeatures;
		rightChangedFeatures.reserve(params->nbFeatures);
		for (int k = 0; k < params->nbFeatures; k++)
			if (bottomLeftCell[k] != bottomLeftBackup[k] || topRightCell[k] != topRightBackup[k])
				rightChangedFeatures.push_back(k);
		std::vector<int> rightTrainingSampleIndices = filterTrainingSamplesForCurrentRegionHeuristic(trainingSampleIndices, rightChangedFeatures);
		std::vector<int> rightManufacturedSampleIndices = filterSampleIndicesForCurrentRegionHeuristic(sampledCellsIndices, manufacturedSampleIndices, rightChangedFeatures);
		int myRightID = recursiveHelperHeuristic(currentDepth + 1, rightTrainingSampleIndices, rightManufacturedSampleIndices);

		bottomLeftCell = bottomLeftBackup;
		topRightCell = topRightBackup;
		nonTrivialFeatures = nonTrivialFeaturesBackup;

		rebornTree[nodeID].leftChild = myLeftID;
		rebornTree[nodeID].rightChild = myRightID;
		rebornTree[nodeID].depth = currentDepth;
		return nodeID;
	}
}

void BornAgainDecisionTree::buildHeuristicInternal(bool trainingDataFirst)
{
	iterationsDP = 0;
	regionsMemorizedDP = 0;
	finalSplits = 0;
	finalLeaves = 0;
	finalDepth = 0;
	bottomLeftCell.clear();
	topRightCell.clear();
	nonTrivialFeatures.clear();
	nonTrivialFeaturesBeforeSplits.clear();
	heuristicTrainingCellIndices.clear();
	heuristicTrainingClasses.clear();
	heuristicRootTrainingSampleIndices.clear();
	heuristicRootManufacturedSampleIndices.clear();
	heuristicIndependentFeatures.clear();
	heuristicPreFilterChecks = 0;
	heuristicExactMipChecks = 0;
	heuristicExactMipSkippedBySize = 0;
	heuristicImpuritiesDetectedByMip = 0;
	heuristicLowerBoundChecks = 0;
	heuristicImpuritiesDetectedByLowerBound = 0;
	heuristicForestSplits = 0;
	heuristicFallbackSplits = 0;
	heuristicKPathChecks = 0;
	heuristicKPathCertified = 0;
	heuristicKPathRejected = 0;
	heuristicKPathNodes = 0;
	heuristicProgressInterval = 0;
	heuristicLowerBoundMaxFeatures = -1;
	heuristicExactMipMaxFeatures = 16;
	heuristicSplitStrategy = SPLIT_FOREST_FREQUENCY;
	heuristicKPathEnabled = params->nbClasses >= 2;
	const char * lowerBoundMaxFeatures = std::getenv("BA_HEURISTIC_LB_MAX_FEATURES");
	if (lowerBoundMaxFeatures != nullptr && lowerBoundMaxFeatures[0] != '\0')
		heuristicLowerBoundMaxFeatures = std::atoi(lowerBoundMaxFeatures);
	const char * exactMipMaxFeatures = std::getenv("BA_HEURISTIC_MIP_MAX_FEATURES");
	if (exactMipMaxFeatures != nullptr && exactMipMaxFeatures[0] != '\0')
		heuristicExactMipMaxFeatures = std::atoi(exactMipMaxFeatures);
	const char * splitStrategy = std::getenv("BA_HEURISTIC_SPLIT_STRATEGY");
	if (splitStrategy != nullptr && splitStrategy[0] != '\0')
	{
		std::string strategy(splitStrategy);
		if (strategy == "1" || strategy == "frequency" || strategy == "forest_frequency" || strategy == "most_frequent")
			heuristicSplitStrategy = SPLIT_FOREST_FREQUENCY;
		else if (strategy == "2" || strategy == "balance" || strategy == "leaf_balance" || strategy == "reachable_leaf_balance")
			heuristicSplitStrategy = SPLIT_REACHABLE_LEAF_BALANCE;
		else
			throw std::string("ERROR: BA_HEURISTIC_SPLIT_STRATEGY MUST BE frequency OR leaf_balance");
	}
	const char * kPathEnabled = std::getenv("BA_KPATH");
	if (kPathEnabled != nullptr && kPathEnabled[0] != '\0')
		heuristicKPathEnabled = std::atoi(kPathEnabled) != 0;
	const char * progressInterval = std::getenv("BA_HEURISTIC_PROGRESS_INTERVAL");
	if (progressInterval != nullptr && progressInterval[0] != '\0')
		heuristicProgressInterval = (unsigned long int)std::atol(progressInterval);
	oneHotFeatureCanBeZeroCurrent.clear();
	oneHotFeatureCanBeOneCurrent.clear();
	oneHotZeroSampleTopCell.clear();
	oneHotOneSampleBottomCell.clear();
	oneHotGroupCanBeOneCountCurrent.clear();
	oneHotGroupForcedFeatureCurrent.clear();
	oneHotGroupCandidateOneFeaturesCurrent.clear();

	// Get the ordered Hyperplanes
	orderedHyperplaneLevelsHeuristic = randomForest->getHyperplanes();
	std::vector<bool> featureUsedInForest = getUsedFeaturesInForest();
	heuristicSplitThresholdTemplate.assign(params->nbFeatures, std::vector<int>());
	for (int feature = 0; feature < params->nbFeatures; feature++)
		heuristicSplitThresholdTemplate[feature].assign(
			std::max<int>(0, (int)orderedHyperplaneLevelsHeuristic[feature].size() - 1), 0);
	heuristicKPathNodeSplitIndex.assign(params->nbTrees, std::vector<int>());
	for (int treeIndex = 0; treeIndex < params->nbTrees; treeIndex++)
	{
		heuristicKPathNodeSplitIndex[treeIndex].assign(randomForest->trees[treeIndex].size(), -1);
		for (int nodeIndex = 0; nodeIndex < (int)randomForest->trees[treeIndex].size(); nodeIndex++)
		{
			const Node & node = randomForest->trees[treeIndex][nodeIndex];
			if (node.nodeType == Node::NODE_INTERNAL)
			{
				const int feature = node.splitFeature;
				std::vector<double>::const_iterator splitIt = std::find(
					orderedHyperplaneLevelsHeuristic[feature].cbegin(),
					orderedHyperplaneLevelsHeuristic[feature].cend(),
					node.splitValue);
				if (splitIt != orderedHyperplaneLevelsHeuristic[feature].cend())
				{
					int splitIndex = (int)std::distance(orderedHyperplaneLevelsHeuristic[feature].cbegin(), splitIt);
					heuristicKPathNodeSplitIndex[treeIndex][nodeIndex] = splitIndex;
				}
			}
		}
	}
	heuristicKPathMinPairMarginSuffix.assign(
		params->nbTrees + 1,
		std::vector<std::vector<double>>(
			params->nbClasses,
			std::vector<double>(params->nbClasses, 0.0)));
	for (int treeIndex = params->nbTrees - 1; treeIndex >= 0; treeIndex--)
	{
		std::vector<std::vector<double>> treeMinPairMargin(
			params->nbClasses,
			std::vector<double>(params->nbClasses, 1.e100));
		for (const LeafRegion & leaf : randomForest->leafRegions[treeIndex])
		{
			const Node & leafNode = randomForest->trees[treeIndex][leaf.leafNodeIndex];
			for (int candidate = 0; candidate < params->nbClasses; candidate++)
				for (int competitor = 0; competitor < params->nbClasses; competitor++)
					if (candidate != competitor)
					{
						const double margin =
							leafNode.probabilities[candidate] - leafNode.probabilities[competitor];
						if (margin < treeMinPairMargin[candidate][competitor])
							treeMinPairMargin[candidate][competitor] = margin;
					}
		}
		for (int candidate = 0; candidate < params->nbClasses; candidate++)
			for (int competitor = 0; competitor < params->nbClasses; competitor++)
				if (candidate != competitor)
					heuristicKPathMinPairMarginSuffix[treeIndex][candidate][competitor] =
						heuristicKPathMinPairMarginSuffix[treeIndex + 1][candidate][competitor]
						+ (treeMinPairMargin[candidate][competitor] == 1.e100
							? 0.0
							: treeMinPairMargin[candidate][competitor]);
	}
	originalGridCellsReported = 1.0L;
	for (int feature = 0; feature < params->nbFeatures; feature++)
		originalGridCellsReported *= (long double)orderedHyperplaneLevelsHeuristic[feature].size();
	originalFeasibleCellUpperBoundReported = computeTypedFeasibleCellUpperBound(orderedHyperplaneLevelsHeuristic, featureUsedInForest);
	filteredGridCellsReported = originalGridCellsReported;
	filteredFeasibleCellUpperBoundReported = originalFeasibleCellUpperBoundReported;
	useTrainingDataHeuristic = trainingDataFirst;

	// Initialize the solver
	
	// Initialize the original region
	for (int k = 0; k < params->nbFeatures; k++)
	{
		bottomLeftCell.push_back(0); // Initializing the bottom left cell
		topRightCell.push_back((int)orderedHyperplaneLevelsHeuristic[k].size()-1); // Initializing the top right cell
		if (bottomLeftCell[k] != topRightCell[k]) nonTrivialFeatures.insert(k); // Keeping track of the features which are non-trivial
		if (!params->hasOneHotGroups || params->featureToOneHotGroup[k] == -1)
			heuristicIndependentFeatures.push_back(k);
	}

	oneHotZeroMaxCell = std::vector<int>(params->nbFeatures, -1);
	oneHotOneMinCell = std::vector<int>(params->nbFeatures, INT_MAX);
	if (params->hasOneHotGroups)
	{
		for (const std::vector<int> & group : params->oneHotGroups)
		{
			for (int feature : group)
			{
				for (int cellIndex = 0; cellIndex < (int)orderedHyperplaneLevelsHeuristic[feature].size(); cellIndex++)
				{
					if (orderedHyperplaneLevelsHeuristic[feature][cellIndex] <= 0.5)
						oneHotZeroMaxCell[feature] = cellIndex;
					else if (oneHotOneMinCell[feature] == INT_MAX)
						oneHotOneMinCell[feature] = cellIndex;
				}
				if (oneHotZeroMaxCell[feature] == -1 || oneHotOneMinCell[feature] == INT_MAX)
					throw std::string("ERROR: ONE-HOT FEATURE DOES NOT HAVE DISTINCT 0/1 CELLS IN THE HEURISTIC FEATURE SPACE");
			}
		}

		if (!applyOneHotConstraintsHeuristic())
			throw std::string("ERROR: ROOT REGION IS INFEASIBLE UNDER THE PROVIDED ONE-HOT CONSTRAINTS");
	}

	nonTrivialFeaturesBeforeSplits = nonTrivialFeatures;
	if (useTrainingDataHeuristic)
		loadTrainingDataHeuristic();

	// Initialize other data structures and call the recursive construction procedure
	sampledCellsIndices = std::vector<std::vector<unsigned short int>>(params->nbCellsSampled, std::vector<unsigned short int>(params->nbFeatures, 0));
	classSampledCells = std::vector<unsigned short int>(params->nbCellsSampled);
	if (params->hasOneHotGroups)
		rebuildOneHotStateHeuristic();
	sampleCellsHeuristic((unsigned int)params->nbCellsSampled);
	heuristicRootManufacturedSampleIndices.reserve(params->nbCellsSampled);
	for (int sampleIndex = 0; sampleIndex < params->nbCellsSampled; sampleIndex++)
	{
		classSampledCells[sampleIndex] = (unsigned short int)classifyCellIndicesHeuristic(sampledCellsIndices[sampleIndex]);
		heuristicRootManufacturedSampleIndices.push_back(sampleIndex);
	}
	std::cout << "----- HEURISTIC MANUFACTURED SAMPLES:             " << heuristicRootManufacturedSampleIndices.size() << std::endl;
	recursiveHelperHeuristic(0, heuristicRootTrainingSampleIndices, heuristicRootManufacturedSampleIndices);

}

void BornAgainDecisionTree::buildHeuristic()
{
	buildHeuristicInternal(false);
}

void BornAgainDecisionTree::buildTrainingDataHeuristic()
{
	buildHeuristicInternal(true);
}

void BornAgainDecisionTree::buildWorstCasePruned()
{
	iterationsDP = 0;
	regionsMemorizedDP = 0;
	finalObjective = 0;
	finalSplits = 0;
	finalLeaves = 0;
	finalDepth = 0;
	heuristicPreFilterChecks = 0;
	heuristicExactMipChecks = 0;
	heuristicImpuritiesDetectedByMip = 0;
	rebornTree.clear();

	const std::vector<std::vector<double>> orderedHyperplanes = randomForest->getHyperplanes();
	const std::vector<bool> featureUsedInForest = getUsedFeaturesInForest();
	originalGridCellsReported = 1.0L;
	for (int feature = 0; feature < params->nbFeatures; feature++)
		originalGridCellsReported *= (long double)orderedHyperplanes[feature].size();
	originalFeasibleCellUpperBoundReported = computeTypedFeasibleCellUpperBound(orderedHyperplanes, featureUsedInForest);
	filteredGridCellsReported = originalGridCellsReported;
	filteredFeasibleCellUpperBoundReported = originalFeasibleCellUpperBoundReported;

	std::vector<int> binaryZeroMaxCell(params->nbFeatures, -1);
	std::vector<int> binaryOneMinCell(params->nbFeatures, INT_MAX);
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		if (!params->isBinaryFeature(feature)) continue;
		for (int cellIndex = 0; cellIndex < (int)orderedHyperplanes[feature].size(); cellIndex++)
		{
			if (orderedHyperplanes[feature][cellIndex] <= 0.5)
				binaryZeroMaxCell[feature] = cellIndex;
			else if (binaryOneMinCell[feature] == INT_MAX)
				binaryOneMinCell[feature] = cellIndex;
		}
		if (featureUsedInForest[feature] && (binaryZeroMaxCell[feature] == -1 || binaryOneMinCell[feature] == INT_MAX))
			throw std::string("ERROR: BINARY FEATURE DOES NOT HAVE DISTINCT 0/1 STATES IN THE WORST-CASE TREE CONSTRUCTION");
	}

	std::vector<int> orderedDimensions;
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		int groupIndex = params->featureToOneHotGroup[feature];
		if (groupIndex == -1)
			orderedDimensions.push_back(feature);
		else if (!params->oneHotGroups[groupIndex].empty()
			&& params->oneHotGroups[groupIndex][0] == feature)
			orderedDimensions.push_back(feature);
	}

	std::vector<double> defaultSample(params->nbFeatures, 0.0);
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		if (params->featureToOneHotGroup[feature] != -1)
			defaultSample[feature] = 0.0;
		else if ((int)orderedHyperplanes[feature].size() > 0)
			defaultSample[feature] = params->isBinaryFeature(feature)
				? (binaryZeroMaxCell[feature] >= 0 ? orderedHyperplanes[feature][binaryZeroMaxCell[feature]] : 0.0)
				: orderedHyperplanes[feature][0];
	}
	for (int groupIndex = 0; groupIndex < (int)params->oneHotGroups.size(); groupIndex++)
	{
		bool assignedHiddenRepresentative = false;
		for (int feature : params->oneHotGroups[groupIndex])
			if (!featureUsedInForest[feature])
			{
				defaultSample[feature] = 1.0;
				assignedHiddenRepresentative = true;
				break;
			}
		if (!assignedHiddenRepresentative && !params->oneHotGroups[groupIndex].empty())
			defaultSample[params->oneHotGroups[groupIndex][0]] = 1.0;
	}

	struct Obj6TempNode
	{
		bool isLeaf = false;
		int classification = -1;
		int splitFeature = -1;
		double splitValue = -1.e30;
		std::shared_ptr<Obj6TempNode> leftChild;
		std::shared_ptr<Obj6TempNode> rightChild;
		std::size_t signature = 0;
	};
	using Obj6NodePtr = std::shared_ptr<Obj6TempNode>;
	const int OTHER_GROUP_STATE = -1;

	auto hashCombine = [](std::size_t seed, std::size_t value) -> std::size_t
	{
		return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
	};

	std::function<bool(const Obj6NodePtr &, const Obj6NodePtr &)> sameSubtree;
	sameSubtree = [&sameSubtree](const Obj6NodePtr & lhs, const Obj6NodePtr & rhs) -> bool
	{
		if (lhs.get() == rhs.get()) return true;
		if (!lhs || !rhs) return false;
		if (lhs->signature != rhs->signature) return false;
		if (lhs->isLeaf != rhs->isLeaf) return false;
		if (lhs->isLeaf) return lhs->classification == rhs->classification;
		return lhs->splitFeature == rhs->splitFeature
			&& lhs->splitValue == rhs->splitValue
			&& sameSubtree(lhs->leftChild, rhs->leftChild)
			&& sameSubtree(lhs->rightChild, rhs->rightChild);
	};

	auto makeLeaf = [&](int classification) -> Obj6NodePtr
	{
		iterationsDP++; // Count elementary regions before bottom-up pruning.
		Obj6NodePtr node = std::make_shared<Obj6TempNode>();
		node->isLeaf = true;
		node->classification = classification;
		node->signature = hashCombine((std::size_t)1469598103934665603ULL, std::hash<int>{}(classification));
		return node;
	};

	auto makeInternal = [&](int splitFeature, double splitValue, const Obj6NodePtr & leftChild, const Obj6NodePtr & rightChild) -> Obj6NodePtr
	{
		iterationsDP++; // Count internal regions even when this split is pruned.
		if (!leftChild) return rightChild;
		if (!rightChild) return leftChild;
		if (leftChild->isLeaf && rightChild->isLeaf && leftChild->classification == rightChild->classification)
			return leftChild;
		if (sameSubtree(leftChild, rightChild))
			return leftChild;

		Obj6NodePtr node = std::make_shared<Obj6TempNode>();
		node->isLeaf = false;
		node->splitFeature = splitFeature;
		node->splitValue = splitValue;
		node->leftChild = leftChild;
		node->rightChild = rightChild;
		std::size_t signature = hashCombine((std::size_t)1099511628211ULL, std::hash<int>{}(splitFeature));
		signature = hashCombine(signature, std::hash<double>{}(splitValue));
		signature = hashCombine(signature, leftChild->signature);
		signature = hashCombine(signature, rightChild->signature);
		node->signature = signature;
		return node;
	};

	std::function<Obj6NodePtr(int, std::vector<double>)> buildFromDimension;
	std::function<Obj6NodePtr(int, int, int, std::vector<double>)> buildContinuousChain;
	std::function<Obj6NodePtr(int, const std::vector<int> &, const std::vector<int> &, int, std::vector<double>)> buildOneHotChain;

	buildContinuousChain = [&](int dimensionPosition, int feature, int cellIndex, std::vector<double> currentSample) -> Obj6NodePtr
	{
		if (cellIndex >= (int)orderedHyperplanes[feature].size())
			throw std::string("ERROR: INVALID CELL INDEX IN obj 6");
		if (cellIndex == (int)orderedHyperplanes[feature].size() - 1)
		{
			currentSample[feature] = orderedHyperplanes[feature][cellIndex];
			return buildFromDimension(dimensionPosition + 1, currentSample);
		}

		std::vector<double> leftSample = currentSample;
		leftSample[feature] = orderedHyperplanes[feature][cellIndex];
		Obj6NodePtr leftChild = buildFromDimension(dimensionPosition + 1, leftSample);
		Obj6NodePtr rightChild = buildContinuousChain(dimensionPosition, feature, cellIndex + 1, currentSample);
		return makeInternal(feature, orderedHyperplanes[feature][cellIndex], leftChild, rightChild);
	};

	buildOneHotChain = [&](int dimensionPosition, const std::vector<int> & groupFeatures, const std::vector<int> & hiddenFeatures, int choiceIndex, std::vector<double> currentSample) -> Obj6NodePtr
	{
		std::vector<int> explicitChoices;
		for (int feature : groupFeatures)
			if (featureUsedInForest[feature])
				explicitChoices.push_back(feature);
		if (!hiddenFeatures.empty())
			explicitChoices.push_back(OTHER_GROUP_STATE);

		if (explicitChoices.empty())
			throw std::string("ERROR: EMPTY ONE-HOT STATE SPACE IN obj 6");

		auto assignChoice = [&](int chosenFeature, std::vector<double> & sample)
		{
			for (int feature : groupFeatures) sample[feature] = 0.0;
			if (chosenFeature == OTHER_GROUP_STATE)
			{
				for (int feature : hiddenFeatures) sample[feature] = 0.0;
				if (!hiddenFeatures.empty())
					sample[hiddenFeatures[0]] = 1.0;
			}
			else
				sample[chosenFeature] = 1.0;
		};

		if (choiceIndex == (int)explicitChoices.size() - 1)
		{
			assignChoice(explicitChoices[choiceIndex], currentSample);
			return buildFromDimension(dimensionPosition + 1, currentSample);
		}

		int splitFeature = explicitChoices[choiceIndex];
		if (splitFeature == OTHER_GROUP_STATE)
		{
			assignChoice(splitFeature, currentSample);
			return buildFromDimension(dimensionPosition + 1, currentSample);
		}

		std::vector<double> rightSample = currentSample;
		assignChoice(splitFeature, rightSample);
		Obj6NodePtr rightChild = buildFromDimension(dimensionPosition + 1, rightSample);
		Obj6NodePtr leftChild = buildOneHotChain(dimensionPosition, groupFeatures, hiddenFeatures, choiceIndex + 1, currentSample);
		return makeInternal(splitFeature, 0.5, leftChild, rightChild);
	};

	buildFromDimension = [&](int dimensionPosition, std::vector<double> currentSample) -> Obj6NodePtr
	{
		if (dimensionPosition >= (int)orderedDimensions.size())
			return makeLeaf(randomForest->majorityClass(currentSample));

		int feature = orderedDimensions[dimensionPosition];
		int oneHotGroup = params->featureToOneHotGroup[feature];
		if (oneHotGroup != -1 && params->oneHotGroups[oneHotGroup][0] == feature)
		{
			const std::vector<int> & groupFeatures = params->oneHotGroups[oneHotGroup];
			std::vector<int> hiddenFeatures;
			for (int groupFeature : groupFeatures)
				if (!featureUsedInForest[groupFeature])
					hiddenFeatures.push_back(groupFeature);

			bool hasExplicitUsedFeature = false;
			for (int groupFeature : groupFeatures)
				if (featureUsedInForest[groupFeature])
				{
					hasExplicitUsedFeature = true;
					break;
				}

			if (!hasExplicitUsedFeature)
			{
				for (int groupFeature : groupFeatures) currentSample[groupFeature] = 0.0;
				if (!hiddenFeatures.empty())
					currentSample[hiddenFeatures[0]] = 1.0;
				else
					currentSample[groupFeatures[0]] = 1.0;
				return buildFromDimension(dimensionPosition + 1, currentSample);
			}

			return buildOneHotChain(dimensionPosition, groupFeatures, hiddenFeatures, 0, currentSample);
		}

		if (params->isBinaryFeature(feature))
		{
			if (!featureUsedInForest[feature])
			{
				currentSample[feature] = binaryZeroMaxCell[feature] >= 0 ? orderedHyperplanes[feature][binaryZeroMaxCell[feature]] : 0.0;
				return buildFromDimension(dimensionPosition + 1, currentSample);
			}

			std::vector<double> leftSample = currentSample;
			leftSample[feature] = orderedHyperplanes[feature][binaryZeroMaxCell[feature]];
			Obj6NodePtr leftChild = buildFromDimension(dimensionPosition + 1, leftSample);

			std::vector<double> rightSample = currentSample;
			rightSample[feature] = orderedHyperplanes[feature][binaryOneMinCell[feature]];
			Obj6NodePtr rightChild = buildFromDimension(dimensionPosition + 1, rightSample);
			return makeInternal(feature, 0.5, leftChild, rightChild);
		}

		if ((int)orderedHyperplanes[feature].size() <= 1 || !featureUsedInForest[feature])
		{
			currentSample[feature] = orderedHyperplanes[feature][0];
			return buildFromDimension(dimensionPosition + 1, currentSample);
		}

		return buildContinuousChain(dimensionPosition, feature, 0, currentSample);
	};

	Obj6NodePtr root = buildFromDimension(0, defaultSample);

	std::function<int(const Obj6NodePtr &, int)> materializeTree = [&](const Obj6NodePtr & node, int depth) -> int
	{
		if (!node) throw std::string("ERROR: NULL NODE IN obj 6");
		int nodeID = (int)rebornTree.size();
		rebornTree.push_back(Node());
		rebornTree[nodeID].nodeID = nodeID;
		rebornTree[nodeID].depth = depth;
		if (node->isLeaf)
		{
			rebornTree[nodeID].nodeType = Node::NODE_LEAF;
			rebornTree[nodeID].classification = node->classification;
			finalLeaves++;
			if ((unsigned int)depth > finalDepth) finalDepth = (unsigned int)depth;
			return nodeID;
		}

		rebornTree[nodeID].nodeType = Node::NODE_INTERNAL;
		rebornTree[nodeID].splitFeature = node->splitFeature;
		rebornTree[nodeID].splitValue = node->splitValue;
		finalSplits++;
		int leftChild = materializeTree(node->leftChild, depth + 1);
		int rightChild = materializeTree(node->rightChild, depth + 1);
		rebornTree[nodeID].leftChild = leftChild;
		rebornTree[nodeID].rightChild = rightChild;
		return nodeID;
	};

	materializeTree(root, 0);
}
