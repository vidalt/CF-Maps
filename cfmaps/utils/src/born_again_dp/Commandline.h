#ifndef COMMAND_LINE_H
#define COMMAND_LINE_H

#include <iostream>
#include <string>

class Commandline
{
public:

	std::string instance_name;		// Instance path
	std::string output_name;		// Output path
	bool command_ok;				// Boolean to check if the command line is valid
	int nbTrees;					// Hard limit on the number of trees (defaults to the number of trees from the input data)
	int objectiveFunction;			// 0 = Depth ; 1 = NbLeaves ; 2 = Depth then NbLeaves ; 3 = NbLeaves then Depth (not yet implemented) ; 4 = Sampler-first heuristic ; 5 = Training-data-first heuristic ; 6 = Full worst-case tree pruned bottom-up ; 7 = Capped certified inner approximation
	int seed;						// Random seed (only impacts the heuristic)
	int nbCellsSampled;				// Number of sampled cells used by the heuristic objectives
	std::string oneHotGroupsStr;	// One-hot encoded feature groups (format: "0,1,2;3,4")
	std::string trainingCsvPath;	// Optional training CSV used to guide the heuristic split search
	std::string featureListPath;	// Optional path to the featurelist CSV

	// Constructor
	Commandline(int argc, char* argv[])
	{
		if (argc < 3 || argc % 2 == 0)
		{
			std::cout << "ISSUE WITH THE NUMBER OF COMMANDLINE ARGUMENTS: " << argc << std::endl;
			command_ok = false;
		}
		else
		{
			// Default parameter values
			command_ok = true;
			instance_name = std::string(argv[1]);
			output_name = std::string(argv[2]);
			nbTrees = -1;
			objectiveFunction = 7;
			seed = 1;
			nbCellsSampled = 250;
			oneHotGroupsStr = "";
			trainingCsvPath = "";
			featureListPath = "";
			for (int i = 3; i < argc; i += 2)
			{
				if (std::string(argv[i]) == "-trees")
					nbTrees = atoi(argv[i + 1]);
				else if (std::string(argv[i]) == "-obj")
					objectiveFunction = atoi(argv[i + 1]);
				else if (std::string(argv[i]) == "-seed")
					seed = atoi(argv[i + 1]);
				else if (std::string(argv[i]) == "-samples")
					nbCellsSampled = atoi(argv[i + 1]);
				else if (std::string(argv[i]) == "-onehot")
					oneHotGroupsStr = std::string(argv[i + 1]);
				else if (std::string(argv[i]) == "-traincsv")
					trainingCsvPath = std::string(argv[i + 1]);
				else if (std::string(argv[i]) == "-featurelist")
					featureListPath = std::string(argv[i + 1]);
				else
				{
					std::cout << "----- NON RECOGNIZED ARGUMENT: " << std::string(argv[i]) << std::endl;
					command_ok = false;
				}
			}
			if (objectiveFunction < 0 || objectiveFunction > 7 || objectiveFunction == 3)
			{
				std::cout << "----- -obj MUST BE ONE OF 0, 1, 2, 4, 5, 6, OR 7" << std::endl;
				command_ok = false;
			}
			if (!oneHotGroupsStr.empty() && objectiveFunction != 4 && objectiveFunction != 5 && objectiveFunction != 6 && objectiveFunction != 7)
			{
				std::cout << "----- -onehot IS CURRENTLY ONLY SUPPORTED WITH -obj 4, -obj 5, -obj 6, OR -obj 7" << std::endl;
				command_ok = false;
			}
			if (nbCellsSampled <= 0)
			{
				std::cout << "----- -samples MUST BE STRICTLY POSITIVE" << std::endl;
				command_ok = false;
			}
		}
	}
};
#endif
