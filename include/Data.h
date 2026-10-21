#ifndef RANDOMFOREST_DATA_H
#define RANDOMFOREST_DATA_H

#include <iostream>
#include <vector>
#include <map>
#include <fstream>
#include <string>
#include <sstream>
#include <iterator>
#include <random>
#include <algorithm>
#include <ctime>
#include <functional>

using namespace std;

vector<string> splitBySpace(string &sentence);

class Data
{
private:
    vector<vector<double>> features;
    vector<int> target;
    int featureSize = 0;
    int samplesSize = 0;
    bool isTrain;
    vector<int> featuresVec;
    vector<int> samplesVec;

public:
    Data(bool isTrain = true, int size = 70000, int featuresSize = 12);

    void read(const string &filename);

    void readCSV(const string &filename);

    Data makeSubset(const vector<int> &indices) const;

    double readFeature(int sampleIndex, int featureIndex);

    int readTarget(int sampleIndex);

    int getSampleSize();

    int getFeatureSize();

    vector<int> generateSample(int &num, mt19937 &rng);

    vector<int> generateFeatures(function<int(int)> &func, mt19937 &rng);

    void sortByFeature(vector<int> &samplesVec, int featureIndex);
};

void writeDataToCSV(vector<double> &results,
                    Data &data,
                    const string &filename,
                    bool train);

#endif // RANDOMFOREST_DATA_H
