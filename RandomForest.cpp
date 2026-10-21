#include "include/RandomForest.h"

void RandomForest::fit(Data &trainData) {
    ThreadPool pool(this->nJobs);
    std::vector<std::future<DecisionTree>> results;
    for (int i = 0; i < nEstimators; i++) {
        results.emplace_back(pool.enqueue([&, i] {
            DecisionTree tree(criterion, maxDepth, minSamplesSplit,
                              minSamplesLeaf, eachTreeSamplesNum,
                              maxFeatures, baseSeed + i);
            tree.fit(trainData);
            return tree;
        }));
    }

    for (int i = 0; i < (int)results.size(); i++) {
        decisionTrees[i] = results[i].get();
    }
}

void RandomForest::build_tree_at_index(int index, Data &trainData) {
    DecisionTree tree(criterion, maxDepth, minSamplesSplit, minSamplesLeaf,
                      eachTreeSamplesNum, maxFeatures, baseSeed + index);
    tree.fit(trainData);
    decisionTrees[index] = std::move(tree);
}

double RandomForest::evaluate_accuracy(Data &testData) {
    vector<double> probs = predictProba(testData);
    if (probs.empty()) {
        return 0.0;
    }
    int correct = 0;
    for (int i = 0; i < (int)probs.size(); i++) {
        int predicted = probs[i] >= 0.5 ? 1 : 0;
        if (predicted == testData.readTarget(i)) {
            correct++;
        }
    }
    return 100.0 * correct / probs.size();
}

void RandomForest::norm(vector<double> &total) {
    for (double &i : total) { i /= nEstimators; }
}

void vecAdd(vector<double> &total, vector<double> &part) {
    for (int i = 0; i < total.size(); i++) {
        total[i] += part[i];
    }
}

vector<double> RandomForest::predictProba(Data &Data) {
    ThreadPool pool(this->nJobs);
    vector<future<vector<double>>> poolResults;
    for (int i = 0; i < nEstimators; i++) {
        poolResults.emplace_back(pool.enqueue([&, i] {
            vector<double> results(Data.getSampleSize(), 0);
            decisionTrees[i].predictProba(Data, results);
            return results;
        }));
    }
    vector<double> results(Data.getSampleSize(), 0);
    for (auto &&each : poolResults) {
        auto tmpResults = each.get();
        vecAdd(results, tmpResults);
    }
    norm(results);
    return results;
}
