#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>

using namespace std;
using namespace std::filesystem;

const string INPUT_CSV = "cardio_dataset.csv";
const vector<int> SPLIT_SIZES = {10000, 25000, 50000, 70000};

int main()
{
    if (!exists(INPUT_CSV))
    {
        cerr << "Error: " << INPUT_CSV << " not found\n";
        return 1;
    }

    cout << "Reading " << INPUT_CSV << "...\n";
    ifstream inFile(INPUT_CSV);
    if (!inFile.is_open())
    {
        cerr << "Error: Failed to open " << INPUT_CSV << "\n";
        return 1;
    }

    string header;
    if (!getline(inFile, header))
    {
        cerr << "Error: " << INPUT_CSV << " is empty\n";
        return 1;
    }

    vector<string> rows;
    rows.reserve(70000);

    string line;
    while (getline(inFile, line))
    {
        if (!line.empty() && line != "\r")
        {
            rows.push_back(line);
        }
    }
    inFile.close();

    int totalRows = static_cast<int>(rows.size());
    cout << "Total data rows found: " << totalRows << "\n";

    for (int size : SPLIT_SIZES)
    {
        int count = min(size, totalRows);
        string outFilename = "cardio_" + to_string(size / 1000) + "k.csv";
        cout << "Writing " << outFilename << " with " << count << " rows...\n";

        ofstream outFile(outFilename);
        if (!outFile.is_open())
        {
            cerr << "Error: Failed to create " << outFilename << "\n";
            continue;
        }

        outFile << header << "\n";
        for (int i = 0; i < count; ++i)
        {
            outFile << rows[i] << "\n";
        }
        outFile.close();

        auto sizeInBytes = file_size(outFilename);
        cout << "Created " << outFilename << " (" << sizeInBytes << " bytes)\n";
    }

    cout << "\nDataset splitting completed successfully.\n";
    return 0;
}
