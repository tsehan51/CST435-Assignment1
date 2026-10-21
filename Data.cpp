#include "include/Data.h"

vector<string> splitBySpace(string &sentence)
{
    istringstream iss(sentence);
    return vector<string>{istream_iterator<string>(iss),
                          istream_iterator<string>{}};
}

// Splits a line on an arbitrary delimiter,';' in dataset
static vector<string> splitByDelimiter(const string &sentence, char delimiter)
{
    vector<string> tokens;
    istringstream iss(sentence);
    string token;
    while (getline(iss, token, delimiter))
    {
        tokens.push_back(token);
    }
    return tokens;
}

void writeDataToCSV(vector<double> &results, Data &data,
                    const string &filename, bool train)
{
    ofstream out(filename);
    if (out.is_open())
    {
        out << "id,label";
        if (train)
        {
            out << ",real\n";
        }
        else
        {
            out << "\n";
        }
        int i = 0;
        for (auto each : results)
        {
            out << i << "," << each;
            if (train)
            {
                out << "," << data.readTarget(i) << "\n";
            }
            else
            {
                out << "\n";
            }
            i++;
        }
        out.close();
    }
    else
    {
        cout << "Write File failed" << endl;
    }
}

Data::Data(bool isTrain, int size, int featuresSize)
{
    this->featureSize = featuresSize;
    features.reserve(size);
    samplesVec.reserve(size);
    if (isTrain)
    {
        target.reserve(size);
    }
    this->isTrain = isTrain;
}

void Data::read(const string &filename)
{
    ifstream inputFile;
    inputFile.open(filename.c_str());
    if (!inputFile.is_open())
    {
        cout << "Failed Open" << endl;
    }
    string str;
    int startIndex = this->isTrain ? 1 : 0;
    while (getline(inputFile, str))
    {
        auto results = splitBySpace(str);
        vector<double> sample(this->featureSize, 0);
        for (int i = startIndex; i < results.size(); i++)
        {
            int key = atoi(
                results[i].substr(0, results[i].find(":")).c_str());
            double value = atof(results[i].substr(
                                              results[i].find(":") + 1)
                                    .c_str());
            sample[key] = value;
        }
        this->features.push_back(sample);
        if (this->isTrain)
        {
            target.push_back(atoi(results[0].c_str()));
        }
        samplesVec.push_back(this->samplesSize++);
    }
    inputFile.close();
    featuresVec.reserve(this->featureSize);
    for (int i = 0; i < featureSize; i++)
    {
        featuresVec.push_back(i);
    }
}

void Data::readCSV(const string &filename)
{
    ifstream inputFile(filename.c_str());
    if (!inputFile.is_open())
    {
        cout << "Failed to open " << filename << endl;
        return;
    }
    string line;
    getline(inputFile, line); // skip header row
    while (getline(inputFile, line))
    {
        if (line.empty() || line == "\r")
        {
            continue;
        }
        vector<string> tokens = splitByDelimiter(line, ';');
        // tokens: [id, f0, f1, ..., f11, label]
        if ((int)tokens.size() < 3)
        {
            continue;
        }
        vector<double> sample(this->featureSize, 0.0);
        int featureCount = (int)tokens.size() - 2; // exclude id and label
        for (int i = 0; i < featureCount && i < this->featureSize; i++)
        {
            sample[i] = atof(tokens[i + 1].c_str());
        }
        this->features.push_back(sample);
        this->target.push_back(atoi(tokens.back().c_str()));
        this->samplesVec.push_back(this->samplesSize++);
    }
    inputFile.close();
    this->featuresVec.resize(this->featureSize);
    for (int i = 0; i < this->featureSize; i++)
    {
        this->featuresVec[i] = i;
    }
}

Data Data::makeSubset(const vector<int> &indices) const
{
    Data subset(true, (int)indices.size(), this->featureSize);
    for (int idx : indices)
    {
        subset.features.push_back(this->features[idx]);
        subset.target.push_back(this->target[idx]);
        subset.samplesVec.push_back(subset.samplesSize++);
    }
    subset.featuresVec = this->featuresVec;
    return subset;
}

double Data::readFeature(int sampleIndex, int featureIndex)
{
    return features[sampleIndex][featureIndex];
}

int Data::readTarget(int sampleIndex)
{
    return target[sampleIndex];
}

int Data::getSampleSize()
{
    return (int)features.size();
}

int Data::getFeatureSize()
{
    return featureSize;
}

vector<int> Data::generateSample(int &num, mt19937 &rng)
{
    if (num == -1)
    {
        return samplesVec;
    }
    else
    {
        vector<int> shuffled = samplesVec;
        shuffle(shuffled.begin(), shuffled.end(), rng);
        int take = min(num, (int)shuffled.size());
        return vector<int>(shuffled.begin(), shuffled.begin() + take);
    }
}

vector<int> Data::generateFeatures(function<int(int)> &func, mt19937 &rng)
{
    int m = func(this->getFeatureSize());
    m = min(m, (int)featuresVec.size());
    vector<int> shuffled = featuresVec;
    shuffle(shuffled.begin(), shuffled.end(), rng);
    return vector<int>(shuffled.begin(), shuffled.begin() + m);
}

void Data::sortByFeature(vector<int> &samplesVec, int featureIndex)
{
    sort(samplesVec.begin(), samplesVec.end(), [&](int a, int b)
         { return this->readFeature(a, featureIndex) <
                  this->readFeature(b, featureIndex); });
}
