#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <mutex>
#include <cmath>
#include "include/RandomForest.h"

// ======================= Benchmark configuration =======================
const std::string DATASET_PATH = "cardio_dataset.csv";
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
// =======================================================================

std::mutex logMutex;

struct RunResult
{
    double seconds;
    double accuracy;
};

// Worker function implementing Static Cyclic (Even/Odd) scheduling
// Thread 0 builds even trees (0, 2, 4, ...)
// Thread 1 builds trees (1, 3, 5, ...)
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

int main()
{
    // Load the dataset
    std::cout << "Loading dataset: " << DATASET_PATH << "...\n";
    Data allData(true, 70000, NUM_FEATURES);
    allData.readCSV(DATASET_PATH);
    int n = allData.getSampleSize();
    if (n == 0)
    {
        std::cerr << "No data loaded - check the dataset path.\n";
        return 1;
    }
    std::cout << "Loaded " << n << " samples with "
              << allData.getFeatureSize() << " features.\n";

    // Data spliting (80/20)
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
    Data trainData = allData.makeSubset(trainIdx);
    Data testData = allData.makeSubset(testIdx);
    std::cout << "Train samples: " << trainIdx.size()
              << " | Test samples: " << testIdx.size() << "\n";

    // Runs repetitions of each mode
    std::vector<double> seqTimes, parTimes, seqAccs, parAccs;
    std::cout << "\n=============== BENCHMARK RUNS ===============\n";
    for (int run = 0; run < RUNS; ++run)
    {
        std::cout << "\n--- Run " << (run + 1) << "/" << RUNS << " ---\n";

        RunResult seq, par;
        if (run % 2 == 0)
        {
            std::cout << "[1/2] Sequential execution...\n";
            seq = runSequential(NUM_TREES, trainData, testData);
            std::cout << "[2/2] Parallel execution (" << NUM_THREADS
                      << " threads, even/odd cyclic)...\n";
            par = runParallel(NUM_TREES, NUM_THREADS, trainData, testData);
        }
        else
        {
            std::cout << "[1/2] Parallel execution (" << NUM_THREADS
                      << " threads, even/odd cyclic)...\n";
            par = runParallel(NUM_TREES, NUM_THREADS, trainData, testData);
            std::cout << "[2/2] Sequential execution...\n";
            seq = runSequential(NUM_TREES, trainData, testData);
        }

        seqTimes.push_back(seq.seconds);
        parTimes.push_back(par.seconds);
        seqAccs.push_back(seq.accuracy);
        parAccs.push_back(par.accuracy);

        std::cout << "  Sequential : " << seq.seconds << " s | accuracy "
                  << seq.accuracy << "%\n";
        std::cout << "  Parallel   : " << par.seconds << " s | accuracy "
                  << par.accuracy << "%\n";
        std::cout << "  Run speedup: " << (seq.seconds / par.seconds) << "x\n";
    }

    // Check accuracy of the 2 forest from both mode to ensure they are identical
    double maxAccDiff = 0.0;
    for (int i = 0; i < RUNS; ++i)
    {
        maxAccDiff = std::max(maxAccDiff, std::fabs(seqAccs[i] - parAccs[i]));
    }
    bool correct = maxAccDiff < 1e-9;

    // Perform aggregate statistics
    double meanSeq = mean(seqTimes);
    double meanPar = mean(parTimes);
    double speedup = meanSeq / meanPar;
    double efficiency = (speedup / NUM_THREADS) * 100.0;

    std::cout << "\n============ BENCHMARK SUMMARY ============\n";
    std::cout << "Dataset        : " << DATASET_PATH << " ("
              << trainIdx.size() << " train / " << testIdx.size()
              << " test)\n";
    std::cout << "Configuration  : " << NUM_TREES << " trees, max depth "
              << MAX_DEPTH << ", " << NUM_THREADS << " threads, " << RUNS
              << " runs\n";
    std::cout << "-------------------------------------------\n";
    std::cout << "Sequential time (Ts)  : " << meanSeq << " s  (std dev "
              << stddev(seqTimes) << " s)\n";
    std::cout << "Parallel time   (Tp)  : " << meanPar << " s  (std dev "
              << stddev(parTimes) << " s)\n";
    std::cout << "Speedup (S = Ts/Tp)   : " << speedup << "x\n";
    std::cout << "Parallel efficiency   : " << efficiency << "%\n";
    std::cout << "-------------------------------------------\n";
    std::cout << "Sequential accuracy   : " << mean(seqAccs) << "%\n";
    std::cout << "Parallel accuracy     : " << mean(parAccs) << "%\n";
    std::cout << "Max accuracy diff     : " << maxAccDiff
              << " -> correctness check: " << (correct ? "PASS" : "FAIL")
              << "\n";
    std::cout << "===========================================\n";

    return 0;
}
