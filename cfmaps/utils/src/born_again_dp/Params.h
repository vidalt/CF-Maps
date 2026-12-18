#ifndef PARAMS_H
#define PARAMS_H

#include <string>
#include <vector>
#include <set>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <time.h>
#include <math.h>
#include <climits>
#include <random>
#include <sstream>
#include <cstdlib>
#include <cctype>

class Params
{
public:

	/* GENERAL PARAMETERS */
	int objectiveFunction;					// 0 = Depth ; 1 = NbLeaves ; 2 = Depth then NbLeaves ; 3 = not implemented ; 4/5 = legacy heuristics ; 6 = full tree pruned bottom-up ; 7 = capped certified inner approximation
	int nbCellsSampled;						// Number of cells sampled (for the heuristic BA trees)
	int seed;								// Random seed
	std::default_random_engine generator;	// Random number generator engine
	clock_t startTime;						// Time when the algorithm started (CPU time excluding I/O)
	clock_t stopTime;						// Time when the algorithm stopped (CPU time excluding I/O)

	/* DATASET INFORMATION */
	std::string datasetName;		// Name of the dataset
	std::string ensembleMethod;		// Name of the ensemble method used
	int nbFeatures;				    // Number of features
	int nbClasses;					// Number of classes
	int maxDepth;					// Maximum depth of the decision trees received in input
	int nbTrees;					// Number of trees in the random forest
	bool hasOneHotGroups;			// True when at least one one-hot group is provided
	std::vector<std::vector<int>> oneHotGroups;	// One-hot encoded feature groups
	std::vector<int> featureToOneHotGroup;		// Maps each feature to its one-hot group index (-1 if none)
	bool hasFeatureTypes;			// True when feature types were loaded from a featurelist
	std::vector<char> featureTypes;	// Feature types (B/F/D/...)
	std::string trainingDataCsvPath;			// Optional CSV containing training data to guide the heuristic

	void parseOneHotGroups(const std::string & oneHotGroupsString)
	{
		hasOneHotGroups = false;
		oneHotGroups.clear();
		featureToOneHotGroup = std::vector<int>(nbFeatures, -1);

		std::string cleanedString = oneHotGroupsString;
		cleanedString.erase(std::remove_if(cleanedString.begin(), cleanedString.end(),
			[](unsigned char c) { return std::isspace(c) != 0; }), cleanedString.end());

		if (cleanedString.empty()) return;

		std::stringstream groupsStream(cleanedString);
		std::string groupString;
		while (std::getline(groupsStream, groupString, ';'))
		{
			if (groupString.empty())
				throw std::string("ERROR: EMPTY ONE-HOT GROUP IN -onehot ARGUMENT");

			std::stringstream featuresStream(groupString);
			std::string featureString;
			std::vector<int> group;
			std::set<int> featuresAlreadySeen;
			while (std::getline(featuresStream, featureString, ','))
			{
				if (featureString.empty())
					throw std::string("ERROR: EMPTY FEATURE INDEX IN -onehot ARGUMENT");

				char * endPointer = NULL;
				long feature = std::strtol(featureString.c_str(), &endPointer, 10);
				if (*endPointer != '\0')
					throw std::string("ERROR: NON-INTEGER FEATURE INDEX IN -onehot ARGUMENT: " + featureString);
				if (feature < 0 || feature >= nbFeatures)
					throw std::string("ERROR: ONE-HOT FEATURE INDEX OUT OF RANGE: " + featureString);
				if (!featuresAlreadySeen.insert((int)feature).second)
					throw std::string("ERROR: DUPLICATE FEATURE IN ONE-HOT GROUP: " + featureString);
				if (featureToOneHotGroup[(int)feature] != -1)
					throw std::string("ERROR: FEATURE APPEARS IN MULTIPLE ONE-HOT GROUPS: " + featureString);

				featureToOneHotGroup[(int)feature] = (int)oneHotGroups.size();
				group.push_back((int)feature);
			}

			if (group.size() < 2)
				throw std::string("ERROR: EACH ONE-HOT GROUP MUST CONTAIN AT LEAST TWO FEATURES");

			oneHotGroups.push_back(group);
		}

		hasOneHotGroups = !oneHotGroups.empty();
	}

	void parseFeatureTypes(const std::string & featureListPath)
	{
		hasFeatureTypes = false;
		featureTypes = std::vector<char>(nbFeatures, 'F');
		if (featureListPath.empty()) return;

		std::ifstream featureFile(featureListPath.c_str());
		if (!featureFile.is_open())
			throw std::string("ERROR: IMPOSSIBLE TO READ FEATURELIST from " + featureListPath);

		std::string line;
		if (!std::getline(featureFile, line))
			throw std::string("ERROR: EMPTY FEATURELIST FILE " + featureListPath);

		std::stringstream lineStream(line);
		std::string token;
		std::vector<char> parsedTypes;
		while (std::getline(lineStream, token, ','))
		{
			token.erase(std::remove_if(token.begin(), token.end(),
				[](unsigned char c) { return std::isspace(c) != 0; }), token.end());
			if (token.empty()) continue;
			parsedTypes.push_back((char)std::toupper((unsigned char)token[0]));
		}

		if ((int)parsedTypes.size() == nbFeatures + 1)
			parsedTypes.pop_back();
		if ((int)parsedTypes.size() != nbFeatures)
			throw std::string("ERROR: FEATURELIST LENGTH DOES NOT MATCH NB_FEATURES in " + featureListPath);

		featureTypes = parsedTypes;
		hasFeatureTypes = true;
	}

	bool isBinaryFeature(int feature) const
	{
		return hasFeatureTypes && feature >= 0 && feature < (int)featureTypes.size() && featureTypes[feature] == 'B';
	}
	
		/* CONSTRUCTOR -- Reading main problem parameters from the input file */
		Params(std::ifstream & inputFile, int nbTrees, int objectiveFunction, int seed, const std::string & oneHotGroupsString, const std::string & trainingDataCsvPath, const std::string & featureListPath) : objectiveFunction(objectiveFunction), seed(seed), nbTrees(nbTrees), trainingDataCsvPath(trainingDataCsvPath)
		{
			generator.seed(seed);
			std::string useless;
			inputFile >> useless >> datasetName;
			inputFile >> useless >> ensembleMethod;
		std::getline(inputFile, useless);
		if (nbTrees == -1) inputFile >> useless >> this->nbTrees;
		else inputFile >> useless >> useless;
		inputFile >> useless >> nbFeatures;
		inputFile >> useless >> nbClasses;
		inputFile >> useless >> maxDepth;
			std::getline(inputFile, useless);
			std::getline(inputFile, useless);
			std::getline(inputFile, useless);
			parseOneHotGroups(oneHotGroupsString);
			parseFeatureTypes(featureListPath);

			nbCellsSampled = 250;
		};
};
#endif
