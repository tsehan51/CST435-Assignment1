#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <mutex>
#include <cmath>
#include <iomanip>
#include "include/RandomForest.h"

// ======================= Benchmark configuration =======================
// Number of features in dataset (exclude id column)
const int NUM_FEATURES = 12;
const int NUM_TREES = 100;
const int MAX_DEPTH = 10;

// Static cyclic: thread 0 -> even trees
// thread 1 -> odd trees
const int NUM_THREADS = 2;

// Repetitions per execution mode
const int RUNS = 5;
const bool VERBOSE_TREE_LOGS = false;

// Multi-dataset experiment configuration:
// Set RUN_ALL_DATASETS = true to benchmark across all datasets in DATASET_PATHS.
// Set to false to only run SINGLE_DATASET_PATH.
const bool RUN_ALL_DATASETS = true;

const std::string SINGLE_DATASET_PATH = "cardio_dataset.csv";

const std::vector<std::string> DATASET_PATHS = {
    "cardio_10k.csv",
    "cardio_25k.csv",
    "cardio_50k.csv",
    "cardio_70k.csv"
};
// =======================================================================

std::mutex logMutex;

struct RunResult
{
    double seconds;
    double accuracy;
};

struct BenchmarkResult
{
    std::string datasetPath;
    int totalSamples = 0;
    int trainSamples = 0;
    int testSamples = 0;
    double meanSeqTime = 0.0;
    double stddevSeqTime = 0.0;
    double meanParTime = 0.0;
    double stddevParTime = 0.0;
    double speedup = 0.0;
    double efficiency = 0.0;
    double meanSeqAcc = 0.0;
    double meanParAcc = 0.0;
    double maxAccDiff = 0.0;
    bool correct = false;
};

// Worker function implementing Static Cyclic (Even/Odd) scheduling
// Thread 0 builds even trees (0, 2, 4, ...)
// Thread 1 builds odd trees (1, 3, 5, ...)
void worker_thread(int thread_id, int total_threads, int num_trees,
                   RandomForest &rf, Data &trainData)
{
    for (int tree_idx = thread_id; tree_idx < num_trees; tree_idx += total_threads)
    {
        if (VERBOSE_TREE_LOGS)
        {
            std::lock_guard<std::mutex> lock(logMutex);
            std::cout << "[Thread " << thread_id << "] Training Tree " << tree_idx
                      << (tree_idx % 2 == 0 ? " (Even)" : " (Odd)") << std::endl;
        }

        rf.build_tree_at_index(tree_idx, trainData);
    }
}

// Sequential mode
RunResult runSequential(int num_trees, Data &trainData, Data &testData)
{
    RandomForest rf(num_trees, "gini", "auto", MAX_DEPTH,
                    2, 1, -1, 1, 42);

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < num_trees; ++i)
    {
        rf.build_tree_at_index(i, trainData);
    }
    auto end = std::chrono::high_resolution_clock::now();

    double seconds = std::chrono::duration<double>(end - start).count();
    return {seconds, rf.evaluate_accuracy(testData)};
}

// Parallel mode
RunResult runParallel(int num_trees, int num_threads,
                      Data &trainData, Data &testData)
{
    RandomForest rf(num_trees, "gini", "auto", MAX_DEPTH,
                    2, 1, -1, 1, 42);

    auto start = std::chrono::high_resolution_clock::now();

    std::vector<std::thread> threads;
    for (int i = 0; i < num_threads; ++i)
    {
        threads.emplace_back(worker_thread, i, num_threads, num_trees,
                             std::ref(rf), std::ref(trainData));
    }

    for (auto &t : threads)
    {
        t.join();
    }

    auto end = std::chrono::high_resolution_clock::now();

    double seconds = std::chrono::duration<double>(end - start).count();
    return {seconds, rf.evaluate_accuracy(testData)};
}

static double mean(const std::vector<double> &v)
{
    if (v.empty()) return 0.0;
    double sum = 0.0;
    for (double x : v)
        sum += x;
    return sum / v.size();
}

static double stddev(const std::vector<double> &v)
{
    if (v.size() < 2)
        return 0.0;
    double m = mean(v);
    double acc = 0.0;
    for (double x : v)
        acc += (x - m) * (x - m);
    return std::sqrt(acc / (v.size() - 1));
}

// Benchmark a single dataset
BenchmarkResult benchmarkDataset(const std::string &datasetPath,
                                int num_trees, int num_threads,
                                int runs)
{
    BenchmarkResult res;
    res.datasetPath = datasetPath;

    std::cout << "\n=======================================================\n";
    std::cout << "Loading dataset: " << datasetPath << "...\n";
    Data allData(true, 70000, NUM_FEATURES);
    allData.readCSV(datasetPath);
    int n = allData.getSampleSize();
    if (n == 0)
    {
        std::cerr << "No data loaded - check dataset path: " << datasetPath << "\n";
        return res;
    }
    res.totalSamples = n;
    std::cout << "Loaded " << n << " samples with "
              << allData.getFeatureSize() << " features.\n";

    // Data splitting (80/20)
    // Identical split on every run and every laptop.
    std::vector<int> trainIdx, testIdx;
    trainIdx.reserve(n);
    testIdx.reserve(n / 5 + 1);
    for (int i = 0; i < n; ++i)
    {
        if (i % 5 == 0)
            testIdx.push_back(i);
        else
            trainIdx.push_back(i);
    }
    res.trainSamples = (int)trainIdx.size();
    res.testSamples = (int)testIdx.size();

    Data trainData = allData.makeSubset(trainIdx);
    Data testData = allData.makeSubset(testIdx);
    std::cout << "Train samples: " << res.trainSamples
              << " | Test samples: " << res.testSamples << "\n";

    // Runs repetitions of each mode
    std::vector<double> seqTimes, parTimes, seqAccs, parAccs;
    std::cout << "\n--- Benchmark Runs (" << runs << " repetitions) ---\n";
    for (int run = 0; run < runs; ++run)
    {
        std::cout << "  [Run " << (run + 1) << "/" << runs << "] ";

        RunResult seq, par;
        if (run % 2 == 0)
        {
            seq = runSequential(num_trees, trainData, testData);
            par = runParallel(num_trees, num_threads, trainData, testData);
        }
        else
        {
            par = runParallel(num_trees, num_threads, trainData, testData);
            seq = runSequential(num_trees, trainData, testData);
        }

        seqTimes.push_back(seq.seconds);
        parTimes.push_back(par.seconds);
        seqAccs.push_back(seq.accuracy);
        parAccs.push_back(par.accuracy);

        std::cout << "Seq: " << std::fixed << std::setprecision(3) << seq.seconds << "s ("
                  << std::setprecision(2) << seq.accuracy << "%) | "
                  << "Par: " << std::setprecision(3) << par.seconds << "s ("
                  << std::setprecision(2) << par.accuracy << "%) | "
                  << "Speedup: " << std::setprecision(2) << (seq.seconds / par.seconds) << "x\n";
    }

    // Check accuracy diff
    double maxAccDiff = 0.0;
    for (int i = 0; i < runs; ++i)
    {
        maxAccDiff = std::max(maxAccDiff, std::fabs(seqAccs[i] - parAccs[i]));
    }
    res.correct = (maxAccDiff < 1e-9);
    res.maxAccDiff = maxAccDiff;

    res.meanSeqTime = mean(seqTimes);
    res.stddevSeqTime = stddev(seqTimes);
    res.meanParTime = mean(parTimes);
    res.stddevParTime = stddev(parTimes);
    res.speedup = res.meanSeqTime / res.meanParTime;
    res.efficiency = (res.speedup / num_threads) * 100.0;
    res.meanSeqAcc = mean(seqAccs);
    res.meanParAcc = mean(parAccs);

    std::cout << "\n--- Dataset Summary: " << datasetPath << " ---\n";
    std::cout << "Sequential time (Ts)  : " << std::fixed << std::setprecision(4)
              << res.meanSeqTime << " s (std dev " << res.stddevSeqTime << " s)\n";
    std::cout << "Parallel time   (Tp)  : " << res.meanParTime << " s (std dev "
              << res.stddevParTime << " s)\n";
    std::cout << "Speedup (S = Ts/Tp)   : " << std::setprecision(2) << res.speedup << "x\n";
    std::cout << "Parallel efficiency   : " << std::setprecision(2) << res.efficiency << "%\n";
    std::cout << "Sequential accuracy   : " << std::setprecision(2) << res.meanSeqAcc << "%\n";
    std::cout << "Parallel accuracy     : " << res.meanParAcc << "%\n";
    std::cout << "Correctness check     : " << (res.correct ? "PASS" : "FAIL") << "\n";
    std::cout << "=======================================================\n";

    return res;
}

int main(int argc, char* argv[])
{
    std::vector<std::string> datasetsToRun;

    if (argc > 1)
    {
        std::string arg = argv[1];
        if (arg == "all" || arg == "--all")
        {
            datasetsToRun = DATASET_PATHS;
        }
        else
        {
            datasetsToRun.push_back(arg);
        }
    }
    else
    {
        if (RUN_ALL_DATASETS)
        {
            datasetsToRun = DATASET_PATHS;
        }
        else
        {
            datasetsToRun.push_back(SINGLE_DATASET_PATH);
        }
    }

    std::cout << "=======================================================\n";
    std::cout << "       RANDOM FOREST BENCHMARK (DATASET SCALING)       \n";
    std::cout << "=======================================================\n";
    std::cout << "Configuration:\n";
    std::cout << "  Trees: " << NUM_TREES << " | Max Depth: " << MAX_DEPTH << "\n";
    std::cout << "  Threads: " << NUM_THREADS << " (Static Cyclic Even/Odd)\n";
    std::cout << "  Runs per dataset: " << RUNS << "\n";
    std::cout << "  Datasets to benchmark: " << datasetsToRun.size() << "\n";

    std::vector<BenchmarkResult> results;
    for (const auto &path : datasetsToRun)
    {
        BenchmarkResult r = benchmarkDataset(path, NUM_TREES, NUM_THREADS, RUNS);
        if (r.totalSamples > 0)
        {
            results.push_back(r);
        }
    }

    if (results.size() > 1)
    {
        std::cout << "\n\n";
        std::cout << "================================ MULTI-DATASET SCALABILITY SUMMARY ================================\n";
        std::cout << std::left << std::setw(18) << "Dataset"
                  << std::right << std::setw(9) << "Samples"
                  << std::right << std::setw(17) << "Train / Test"
                  << std::right << std::setw(15) << "Seq Time (Ts)"
                  << std::right << std::setw(15) << "Par Time (Tp)"
                  << std::right << std::setw(11) << "Speedup"
                  << std::right << std::setw(13) << "Efficiency"
                  << std::right << std::setw(10) << "Accuracy"
                  << std::right << std::setw(10) << "Status"
                  << "\n";
        std::cout << std::string(108, '-') << "\n";

        for (const auto &r : results)
        {
            std::string splitInfo = std::to_string(r.trainSamples) + " / " + std::to_string(r.testSamples);
            std::cout << std::left << std::setw(18) << r.datasetPath
                      << std::right << std::setw(9) << r.totalSamples
                      << std::right << std::setw(17) << splitInfo
                      << std::right << std::setw(13) << std::fixed << std::setprecision(3) << r.meanSeqTime << " s"
                      << std::right << std::setw(13) << std::fixed << std::setprecision(3) << r.meanParTime << " s"
                      << std::right << std::setw(10) << std::fixed << std::setprecision(2) << r.speedup << "x"
                      << std::right << std::setw(12) << std::fixed << std::setprecision(1) << r.efficiency << "%"
                      << std::right << std::setw(9) << std::fixed << std::setprecision(2) << r.meanParAcc << "%"
                      << std::right << std::setw(10) << (r.correct ? "PASS" : "FAIL")
                      << "\n";
        }
        std::cout << std::string(108, '=') << "\n";
    }

    return 0;
}
