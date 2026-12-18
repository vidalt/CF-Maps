#include "BornAgainDecisionTree.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <queue>

void BornAgainDecisionTree::buildInnerApproximation()
{
	iterationsDP = 0;
	regionsMemorizedDP = 0;
	finalObjective = 0;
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
	rebornTree.clear();

	const char * liveFirstEnv = std::getenv("BA_INNER_LIVE_FIRST");
	const bool liveFirst = liveFirstEnv != nullptr && std::atoi(liveFirstEnv) != 0;
	unsigned long int minCertifiedRectangles = 1000000;
	const char * minRectanglesEnv = std::getenv("BA_INNER_MIN_RECTANGLES");
	if (minRectanglesEnv != nullptr && minRectanglesEnv[0] != '\0')
	{
		long int parsedMinRectangles = std::atol(minRectanglesEnv);
		if (parsedMinRectangles > 0)
			minCertifiedRectangles = (unsigned long int)parsedMinRectangles;
	}
	const char * lowerBoundMaxFeatures = std::getenv("BA_HEURISTIC_LB_MAX_FEATURES");
	if (lowerBoundMaxFeatures != nullptr && lowerBoundMaxFeatures[0] != '\0')
		heuristicLowerBoundMaxFeatures = std::atoi(lowerBoundMaxFeatures);
	const char * exactMipMaxFeatures = std::getenv("BA_HEURISTIC_MIP_MAX_FEATURES");
	if (exactMipMaxFeatures != nullptr && exactMipMaxFeatures[0] != '\0')
		heuristicExactMipMaxFeatures = std::atoi(exactMipMaxFeatures);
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
	useTrainingDataHeuristic = true;


	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		bottomLeftCell.push_back(0);
		topRightCell.push_back((int)orderedHyperplaneLevelsHeuristic[feature].size() - 1);
		if (bottomLeftCell[feature] != topRightCell[feature]) nonTrivialFeatures.insert(feature);
		if (!params->hasOneHotGroups || params->featureToOneHotGroup[feature] == -1)
			heuristicIndependentFeatures.push_back(feature);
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
					throw std::string("ERROR: ONE-HOT FEATURE DOES NOT HAVE DISTINCT 0/1 CELLS IN THE INNER APPROXIMATION FEATURE SPACE");
			}
		}

		if (!applyOneHotConstraintsHeuristic())
			throw std::string("ERROR: ROOT REGION IS INFEASIBLE UNDER THE PROVIDED ONE-HOT CONSTRAINTS");
	}

	nonTrivialFeaturesBeforeSplits = nonTrivialFeatures;
	loadTrainingDataHeuristic();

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

	std::vector<double> priorityFeatureLower(params->nbFeatures, 0.0);
	std::vector<double> priorityFeatureUpper(params->nbFeatures, 1.0);
	for (int feature = 0; feature < params->nbFeatures; feature++)
	{
		const std::vector<double> & levels = orderedHyperplaneLevelsHeuristic[feature];
		if (!levels.empty())
		{
			priorityFeatureLower[feature] = levels.front() - 1.0;
			priorityFeatureUpper[feature] = levels.back();
		}
		if (!(priorityFeatureUpper[feature] > priorityFeatureLower[feature]))
			priorityFeatureUpper[feature] = priorityFeatureLower[feature] + 1.0;
	}

	struct InnerRegion
	{
		std::vector<unsigned short int> low;
		std::vector<unsigned short int> high;
		std::set<int> nonTrivial;
		std::vector<int> trainingSamples;
		std::vector<int> manufacturedSamples;
		unsigned int depth = 0;
		int nodeID = -1;
		double priority = 0.0;
		unsigned long int serial = 0;
	};

	struct FrontierCompare
	{
		bool liveFirst;
		bool operator()(const InnerRegion & lhs, const InnerRegion & rhs) const
		{
			// Live regions first by training count; otherwise retain baseline ordering.
			if (liveFirst && lhs.trainingSamples.size() != rhs.trainingSamples.size())
				return lhs.trainingSamples.size() < rhs.trainingSamples.size();
			if (lhs.priority != rhs.priority) return lhs.priority < rhs.priority;
			return lhs.serial > rhs.serial;
		}
	};

	std::vector<unsigned char> classHasCertifiedEnvelope(params->nbClasses, 0);
	std::vector<std::vector<unsigned short int>> certifiedEnvelopeLow(params->nbClasses, std::vector<unsigned short int>(params->nbFeatures, 0));
	std::vector<std::vector<unsigned short int>> certifiedEnvelopeHigh(params->nbClasses, std::vector<unsigned short int>(params->nbFeatures, 0));

	auto setCurrentRegion = [&](const InnerRegion & region)
	{
		bottomLeftCell = region.low;
		topRightCell = region.high;
		nonTrivialFeatures = region.nonTrivial;
		if (params->hasOneHotGroups)
			rebuildOneHotStateHeuristic();
	};

	auto clampPriorityFeatureValue = [&](int feature, double value) -> double
	{
		if (value < priorityFeatureLower[feature]) return priorityFeatureLower[feature];
		if (value > priorityFeatureUpper[feature]) return priorityFeatureUpper[feature];
		return value;
	};

	auto cellRangeLowerValue = [&](int feature, unsigned short int lowCell) -> double
	{
		if (lowCell == 0) return priorityFeatureLower[feature];
		return clampPriorityFeatureValue(feature, orderedHyperplaneLevelsHeuristic[feature][lowCell - 1]);
	};

	auto cellRangeUpperValue = [&](int feature, unsigned short int highCell) -> double
	{
		if ((int)highCell >= (int)orderedHyperplaneLevelsHeuristic[feature].size() - 1)
			return priorityFeatureUpper[feature];
		return clampPriorityFeatureValue(feature, orderedHyperplaneLevelsHeuristic[feature][highCell]);
	};

	auto regionDiameter = [&](const InnerRegion & region) -> double
	{
		double squaredDiameter = 0.0;
		for (int feature = 0; feature < params->nbFeatures; feature++)
		{
			double width = cellRangeUpperValue(feature, region.high[feature])
				- cellRangeLowerValue(feature, region.low[feature]);
			squaredDiameter += width * width;
		}
		return std::sqrt(squaredDiameter);
	};

	auto distanceCenterToCertifiedEnvelope = [&](const InnerRegion & region, int targetClass) -> double
	{
		if (!classHasCertifiedEnvelope[targetClass])
			return 1.0;

		double squaredDistance = 0.0;
		for (int feature = 0; feature < params->nbFeatures; feature++)
		{
			double center = 0.5 * (
				cellRangeLowerValue(feature, region.low[feature])
				+ cellRangeUpperValue(feature, region.high[feature]));
			double envelopeLow = cellRangeLowerValue(feature, certifiedEnvelopeLow[targetClass][feature]);
			double envelopeHigh = cellRangeUpperValue(feature, certifiedEnvelopeHigh[targetClass][feature]);
			double delta = 0.0;
			if (center < envelopeLow)
				delta = envelopeLow - center;
			else if (center > envelopeHigh)
				delta = center - envelopeHigh;
			squaredDistance += delta * delta;
		}
		return std::sqrt(squaredDistance);
	};

	auto computePriority = [&](const InnerRegion & region) -> double
	{
		double diameter = regionDiameter(region);
		double margin = 0.0;
		for (int c = 0; c < params->nbClasses; c++)
			margin = std::max<double>(margin, distanceCenterToCertifiedEnvelope(region, c));
		return diameter + margin;
	};

	auto updateCertifiedEnvelope = [&](const InnerRegion & region, int classification)
	{
		if (classification < 0 || classification >= params->nbClasses) return;
		if (!classHasCertifiedEnvelope[classification])
		{
			classHasCertifiedEnvelope[classification] = 1;
			certifiedEnvelopeLow[classification] = region.low;
			certifiedEnvelopeHigh[classification] = region.high;
			return;
		}
		for (int feature = 0; feature < params->nbFeatures; feature++)
		{
			if (region.low[feature] < certifiedEnvelopeLow[classification][feature])
				certifiedEnvelopeLow[classification][feature] = region.low[feature];
			if (region.high[feature] > certifiedEnvelopeHigh[classification][feature])
				certifiedEnvelopeHigh[classification][feature] = region.high[feature];
		}
	};

	auto sampleMajorityOrRepresentativeClass = [&](const InnerRegion & region) -> int
	{
		std::vector<int> nbSamplesClass(params->nbClasses, 0);
		for (int sampleIndex : region.trainingSamples)
			nbSamplesClass[(int)heuristicTrainingClasses[sampleIndex]]++;
		for (int sampleIndex : region.manufacturedSamples)
			nbSamplesClass[(int)classSampledCells[sampleIndex]]++;

		int bestClass = -1;
		int bestCount = -1;
		for (int c = 0; c < params->nbClasses; c++)
			if (nbSamplesClass[c] > bestCount)
			{
				bestCount = nbSamplesClass[c];
				bestClass = c;
			}
		if (bestCount > 0) return bestClass;
		return classifyCellIndicesHeuristic(region.low);
	};

	auto fillLeaf = [&](const InnerRegion & region, int classification, int certified)
	{
		if (region.nodeID < 0 || region.nodeID >= (int)rebornTree.size())
			throw std::string("ERROR: INVALID INNER APPROXIMATION NODE ID");
		finalLeaves++;
		if (region.depth > finalDepth) finalDepth = region.depth;
		rebornTree[region.nodeID].nodeType = Node::NODE_LEAF;
		rebornTree[region.nodeID].splitFeature = -1;
		rebornTree[region.nodeID].splitValue = -1;
		rebornTree[region.nodeID].leftChild = -1;
		rebornTree[region.nodeID].rightChild = -1;
		rebornTree[region.nodeID].classification = classification;
		rebornTree[region.nodeID].nodeID = region.nodeID;
		rebornTree[region.nodeID].depth = (int)region.depth;
		rebornTree[region.nodeID].certified = certified;
	};

	auto tryCertify = [&](const InnerRegion & region, int & certifiedClass, int & suggestedSplitFeature, unsigned short int & suggestedSplitLevel) -> bool
	{
		iterationsDP++;
		setCurrentRegion(region);
		certifiedClass = -1;
		suggestedSplitFeature = -1;
		suggestedSplitLevel = 10000;

		bool mustSplit = false;
		bool regionIsSingleton = nonTrivialFeatures.empty();
		int nbClassesRepresented = 0;
		std::vector<int> nbSamplesClass(params->nbClasses, 0);
		auto registerClass = [&](int sampleClass)
		{
			if (nbSamplesClass[sampleClass] == 0) nbClassesRepresented++;
			nbSamplesClass[sampleClass]++;
		};

		for (int sampleIndex : region.trainingSamples)
			registerClass((int)heuristicTrainingClasses[sampleIndex]);
		for (int sampleIndex : region.manufacturedSamples)
			registerClass((int)classSampledCells[sampleIndex]);
		if (nbClassesRepresented > 1)
			mustSplit = true;

		if (regionIsSingleton)
		{
			certifiedClass = classifyCellIndicesHeuristic(bottomLeftCell);
			return true;
		}
		if (mustSplit)
			return false;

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
				suggestedSplitFeature,
				suggestedSplitLevel);
			heuristicKPathNodes++;
			if (kPathClass >= 0 && kPathClass < params->nbClasses)
			{
				certifiedClass = kPathClass;
				return true;
			}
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


		return false;
	};

	auto findSplit = [&](const InnerRegion & region, int suggestedSplitFeature, unsigned short int suggestedSplitLevel, int & bestSplitFeature, unsigned short int & bestSplitLevel) -> bool
	{
		setCurrentRegion(region);
		bestSplitFeature = -1;
		bestSplitLevel = 10000;
		bool foundSplit = false;
		if (suggestedSplitFeature != -1
			&& suggestedSplitLevel >= bottomLeftCell[suggestedSplitFeature]
			&& suggestedSplitLevel < topRightCell[suggestedSplitFeature]
			&& splitBranchIsFeasibleHeuristic(suggestedSplitFeature, bottomLeftCell[suggestedSplitFeature], suggestedSplitLevel)
			&& splitBranchIsFeasibleHeuristic(suggestedSplitFeature, suggestedSplitLevel + 1, topRightCell[suggestedSplitFeature]))
		{
			bestSplitFeature = suggestedSplitFeature;
			bestSplitLevel = suggestedSplitLevel;
			foundSplit = true;
		}
		if (!foundSplit)
			foundSplit = findForestSplitHeuristic(region.low, region.high, bestSplitFeature, bestSplitLevel);
		if (foundSplit)
		{
			heuristicForestSplits++;
			return true;
		}
		foundSplit = findFallbackSplitHeuristic(bestSplitFeature, bestSplitLevel);
		if (foundSplit)
			heuristicFallbackSplits++;
		return foundSplit;
	};

	auto buildChild = [&](const InnerRegion & parent, int splitFeature, unsigned short int splitLevel, bool leftChild, int childNodeID, unsigned long int serial) -> InnerRegion
	{
		setCurrentRegion(parent);
		if (leftChild)
			topRightCell[splitFeature] = splitLevel;
		else
			bottomLeftCell[splitFeature] = splitLevel + 1;
		refreshFeatureStateHeuristic(splitFeature);
		if (!applyOneHotConstraintsHeuristic())
			throw std::string("ERROR: INNER APPROXIMATION CHILD BECAME INFEASIBLE AFTER APPLYING ONE-HOT CONSTRAINTS");

		std::vector<int> changedFeatures;
		changedFeatures.reserve(params->nbFeatures);
		for (int feature = 0; feature < params->nbFeatures; feature++)
			if (bottomLeftCell[feature] != parent.low[feature] || topRightCell[feature] != parent.high[feature])
				changedFeatures.push_back(feature);

		InnerRegion child;
		child.low = bottomLeftCell;
		child.high = topRightCell;
		child.nonTrivial = nonTrivialFeatures;
		child.trainingSamples = filterTrainingSamplesForCurrentRegionHeuristic(parent.trainingSamples, changedFeatures);
		child.manufacturedSamples = filterSampleIndicesForCurrentRegionHeuristic(sampledCellsIndices, parent.manufacturedSamples, changedFeatures);
		child.depth = parent.depth + 1;
		child.nodeID = childNodeID;
		child.serial = serial;
		child.priority = computePriority(child);
		return child;
	};

	std::priority_queue<InnerRegion, std::vector<InnerRegion>, FrontierCompare> frontier(FrontierCompare{liveFirst});
	rebornTree.push_back(Node());
	rebornTree[0].nodeID = 0;

	InnerRegion root;
	root.low = bottomLeftCell;
	root.high = topRightCell;
	root.nonTrivial = nonTrivialFeatures;
	root.trainingSamples = heuristicRootTrainingSampleIndices;
	root.manufacturedSamples = heuristicRootManufacturedSampleIndices;
	root.depth = 0;
	root.nodeID = 0;
	root.serial = 0;
	root.priority = computePriority(root);
	frontier.push(root);
	regionsMemorizedDP = 1;

	unsigned long int nextSerial = 1;
	while (!frontier.empty() && heuristicKPathCertified < minCertifiedRectangles)
	{
		InnerRegion current = frontier.top();
		frontier.pop();

		int certifiedClass = -1;
		int suggestedSplitFeature = -1;
		unsigned short int suggestedSplitLevel = 10000;
		if (tryCertify(current, certifiedClass, suggestedSplitFeature, suggestedSplitLevel))
		{
			fillLeaf(current, certifiedClass, 1);
			heuristicKPathCertified++;
			updateCertifiedEnvelope(current, certifiedClass);
			continue;
		}

		int bestSplitFeature = -1;
		unsigned short int bestSplitLevel = 10000;
		if (!findSplit(current, suggestedSplitFeature, suggestedSplitLevel, bestSplitFeature, bestSplitLevel))
		{
			fillLeaf(current, sampleMajorityOrRepresentativeClass(current), 0);
			continue;
		}

		finalSplits++;
		rebornTree[current.nodeID].nodeType = Node::NODE_INTERNAL;
		rebornTree[current.nodeID].splitFeature = bestSplitFeature;
		rebornTree[current.nodeID].splitValue = orderedHyperplaneLevelsHeuristic[bestSplitFeature][bestSplitLevel];
		rebornTree[current.nodeID].nodeID = current.nodeID;
		rebornTree[current.nodeID].depth = (int)current.depth;
		rebornTree[current.nodeID].classification = -1;
		rebornTree[current.nodeID].certified = 0;

		int leftNodeID = (int)rebornTree.size();
		rebornTree.push_back(Node());
		rebornTree[leftNodeID].nodeID = leftNodeID;
		int rightNodeID = (int)rebornTree.size();
		rebornTree.push_back(Node());
		rebornTree[rightNodeID].nodeID = rightNodeID;
		rebornTree[current.nodeID].leftChild = leftNodeID;
		rebornTree[current.nodeID].rightChild = rightNodeID;

		frontier.push(buildChild(current, bestSplitFeature, bestSplitLevel, true, leftNodeID, nextSerial++));
		frontier.push(buildChild(current, bestSplitFeature, bestSplitLevel, false, rightNodeID, nextSerial++));
		if ((unsigned long int)frontier.size() > regionsMemorizedDP)
			regionsMemorizedDP = (unsigned long int)frontier.size();
	}

	while (!frontier.empty())
	{
		InnerRegion remaining = frontier.top();
		frontier.pop();
		fillLeaf(remaining, sampleMajorityOrRepresentativeClass(remaining), 0);
	}

	std::cout << "----- INNER EXPLORATION: " << (liveFirst ? "live-first-baseline" : "global") << std::endl;
	std::cout << "----- INNER APPROXIMATION MIN CERTIFIED LEAVES:   " << minCertifiedRectangles << std::endl;
	std::cout << "----- INNER APPROXIMATION CERTIFIED LEAVES:       " << heuristicKPathCertified << std::endl;
	std::cout << "----- INNER APPROXIMATION TOTAL LEAVES:           " << finalLeaves << std::endl;

}
