#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
#include <mutex>
#include <cmath>
#include <iomanip>
#include <string>
#include "include/RandomForest.h"

// ======================= Benchmark Configuration =======================
// Number of features in dataset (exclude id column)
const int NUM_FEATURES = 12;
const int NUM_TREES = 100;
const int MAX_DEPTH = 10;

// Repetitions per execution mode for statistical stability (mean & std dev)
const int RUNS = 5;
const bool VERBOSE_TREE_LOGS = false;

// 1. Thread Scalability Configuration (Strong Scaling)
// Scales across thread counts on the full dataset (cardio_70k.csv)
// Tests p = 1, 2, 4, 6, 8, 12 (matching AMD Ryzen 6-core/12-thread CPU architecture)
const std::vector<int> THREAD_COUNTS = {1, 2, 4, 6, 8, 12};
const std::string DEFAULT_THREAD_SCALING_DATASET = "cardio_70k.csv";

// 2. Dataset Scalability Configuration (Problem / Weak Scaling)
// Scales across dataset sizes (10k, 25k, 50k, 70k) with fixed thread count
const std::vector<std::string> DATASET_PATHS = {
    "cardio_10k.csv",
    "cardio_25k.csv",
    "cardio_50k.csv",
    "cardio_70k.csv"
};
const int DATASET_SCALING_THREADS = 6; // Standard physical-core baseline (or 12)

// Execution flags (when running without CLI arguments)
const bool RUN_THREAD_SCALING = true;
const bool RUN_DATASET_SCALING = true;
// =======================================================================

std::mutex logMutex;

struct RunResult
{
    double seconds;
    double accuracy;
};

struct ThreadScalabilityResult
{
    int threadCount = 1;
    double meanParTime = 0.0;
    double stddevParTime = 0.0;
    double speedup = 0.0;
    double efficiency = 0.0;
    double meanAccuracy = 0.0;
    double maxAccDiff = 0.0;
    bool correct = false;
};

struct DatasetBenchmarkResult
{
    std::string datasetPath;
    int totalSamples = 0;
    int trainSamples = 0;
    int testSamples = 0;
    int numThreads = 0;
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

// Worker function implementing Static Cyclic (Round-Robin) scheduling
// Thread ID 'thread_id' processes trees:
// tree_idx = thread_id, thread_id + total_threads, thread_id + 2*total_threads, ...
void worker_thread(int thread_id, int total_threads, int num_trees,
                   RandomForest &rf, Data &trainData)
{
    for (int tree_idx = thread_id; tree_idx < num_trees; tree_idx += total_threads)
    {
        if (VERBOSE_TREE_LOGS)
        {
            std::lock_guard<std::mutex> lock(logMutex);
            std::cout << "[Thread " << thread_id << "/" << total_threads
                      << "] Training Tree " << tree_idx << std::endl;
        }

        rf.build_tree_at_index(tree_idx, trainData);
    }
}

// Sequential mode: single thread builds all trees 0 .. num_trees-1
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

// Parallel mode: num_threads workers using static cyclic distribution
RunResult runParallel(int num_trees, int num_threads,
                      Data &trainData, Data &testData)
{
    RandomForest rf(num_trees, "gini", "auto", MAX_DEPTH,
                    2, 1, -1, 1, 42);

    auto start = std::chrono::high_resolution_clock::now();

    std::vector<std::thread> threads;
    threads.reserve(num_threads);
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

// Helper function: load CSV and perform 80/20 train/test split once
bool loadAndSplitDataset(const std::string &datasetPath,
                         Data &outTrainData, Data &outTestData,
                         int &totalSamples, int &trainSamples, int &testSamples)
{
    std::cout << "Loading dataset: " << datasetPath << "...\n";
    Data allData(true, 70000, NUM_FEATURES);
    allData.readCSV(datasetPath);
    int n = allData.getSampleSize();
    if (n == 0)
    {
        std::cerr << "Error: No data loaded from " << datasetPath << "\n";
        return false;
    }
    totalSamples = n;
    std::cout << "Loaded " << n << " samples with "
              << allData.getFeatureSize() << " features.\n";

    // Deterministic 80/20 split (indices mod 5 == 0 -> test, rest -> train)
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
    trainSamples = static_cast<int>(trainIdx.size());
    testSamples = static_cast<int>(testIdx.size());

    outTrainData = allData.makeSubset(trainIdx);
    outTestData = allData.makeSubset(testIdx);
    std::cout << "Train samples: " << trainSamples
              << " | Test samples: " << testSamples << "\n";
    return true;
}

// =======================================================================
// EXPERIMENT 1: Thread Scalability Analysis (Strong Scaling)
// Scales p = 1, 2, 4, 6, 8, 12 on a fixed problem size (cardio_70k.csv)
// Calculates Speedup S(p) = Ts / Tp(p) and Efficiency E(p) = S(p)/p * 100%
// =======================================================================
void runThreadScalabilityExperiment(const std::string &datasetPath,
                                    const std::vector<int> &threadCounts,
                                    int num_trees,
                                    int runs)
{
    std::cout << "\n========================================================================\n";
    std::cout << "       EXPERIMENT 1: THREAD SCALABILITY ANALYSIS (STRONG SCALING)       \n";
    std::cout << "           Speedup and Efficiency Across CPU Thread Counts (p)          \n";
    std::cout << "========================================================================\n";

    Data trainData, testData;
    int totalSamples = 0, trainSamples = 0, testSamples = 0;
    if (!loadAndSplitDataset(datasetPath, trainData, testData,
                             totalSamples, trainSamples, testSamples))
    {
        return;
    }

    std::cout << "\nDataset: " << datasetPath << " (" << totalSamples << " samples)\n";
    std::cout << "Trees: " << num_trees << " | Depth: " << MAX_DEPTH << " | Repetitions: " << runs << "\n";
    std::cout << "Thread counts to test: ";
    for (size_t i = 0; i < threadCounts.size(); ++i)
    {
        std::cout << threadCounts[i] << (i + 1 < threadCounts.size() ? ", " : "\n");
    }

    // 1. Measure Sequential Baseline (Ts)
    std::cout << "\n--- Measuring Sequential Baseline (Ts) ---\n";
    std::vector<double> seqTimes, seqAccs;
    for (int r = 0; r < runs; ++r)
    {
        RunResult res = runSequential(num_trees, trainData, testData);
        seqTimes.push_back(res.seconds);
        seqAccs.push_back(res.accuracy);
        std::cout << "  [Seq Run " << (r + 1) << "/" << runs << "] Time: "
                  << std::fixed << std::setprecision(4) << res.seconds << " s | Accuracy: "
                  << std::setprecision(2) << res.accuracy << "%\n";
    }
    double meanSeqTime = mean(seqTimes);
    double stddevSeqTime = stddev(seqTimes);
    double meanSeqAcc = mean(seqAccs);

    std::cout << ">> Sequential Baseline Ts = " << std::fixed << std::setprecision(4)
              << meanSeqTime << " s (std dev " << stddevSeqTime << " s) | Accuracy = "
              << std::setprecision(2) << meanSeqAcc << "%\n";

    // 2. Measure Parallel Execution for each thread count (Tp)
    std::vector<ThreadScalabilityResult> results;

    for (int t : threadCounts)
    {
        std::cout << "\n--- Benchmarking Parallel with " << t << " Thread(s) ---\n";
        std::vector<double> parTimes, parAccs;
        for (int r = 0; r < runs; ++r)
        {
            RunResult res = runParallel(num_trees, t, trainData, testData);
            parTimes.push_back(res.seconds);
            parAccs.push_back(res.accuracy);

            double currentSpeedup = meanSeqTime / res.seconds;
            double currentEfficiency = (currentSpeedup / t) * 100.0;
            std::cout << "  [Run " << (r + 1) << "/" << runs << "] Time: "
                      << std::fixed << std::setprecision(4) << res.seconds << " s | Speedup: "
                      << std::setprecision(2) << currentSpeedup << "x | Efficiency: "
                      << std::setprecision(1) << currentEfficiency << "% | Accuracy: "
                      << std::setprecision(2) << res.accuracy << "%\n";
        }

        ThreadScalabilityResult r;
        r.threadCount = t;
        r.meanParTime = mean(parTimes);
        r.stddevParTime = stddev(parTimes);
        r.speedup = meanSeqTime / r.meanParTime;
        r.efficiency = (r.speedup / t) * 100.0;
        r.meanAccuracy = mean(parAccs);
        r.maxAccDiff = std::fabs(r.meanAccuracy - meanSeqAcc);
        r.correct = (r.maxAccDiff < 1e-9);

        results.push_back(r);
    }

    // Print Formatted Thread Scalability Table
    std::cout << "\n\n";
    std::cout << "================================ THREAD SCALABILITY SUMMARY ================================\n";
    std::cout << "Dataset: " << datasetPath << " | Trees: " << num_trees
              << " | Sequential Baseline (Ts): " << std::fixed << std::setprecision(4) << meanSeqTime << " s\n";
    std::cout << std::string(96, '-') << "\n";
    std::cout << std::left  << std::setw(14) << "Threads (p)"
              << std::right << std::setw(20) << "Par Time Tp (s)"
              << std::right << std::setw(16) << "Speedup S(p)"
              << std::right << std::setw(18) << "Efficiency E(p)"
              << std::right << std::setw(14) << "Accuracy"
              << std::right << std::setw(12) << "Status"
              << "\n";
    std::cout << std::string(96, '-') << "\n";

    // Sequential reference line
    std::cout << std::left  << std::setw(14) << "1 (Seq Ref)"
              << std::right << std::setw(20) << (std::to_string(meanSeqTime).substr(0, 6) + " s")
              << std::right << std::setw(16) << "1.00x"
              << std::right << std::setw(18) << "100.0%"
              << std::right << std::setw(13) << std::fixed << std::setprecision(2) << meanSeqAcc << "%"
              << std::right << std::setw(12) << "BASELINE"
              << "\n";

    for (const auto &r : results)
    {
        std::cout << std::left  << std::setw(14) << r.threadCount
                  << std::right << std::setw(20) << (std::to_string(r.meanParTime).substr(0, 6) + " s")
                  << std::right << std::setw(15) << std::fixed << std::setprecision(2) << r.speedup << "x"
                  << std::right << std::setw(17) << std::fixed << std::setprecision(1) << r.efficiency << "%"
                  << std::right << std::setw(13) << std::fixed << std::setprecision(2) << r.meanAccuracy << "%"
                  << std::right << std::setw(12) << (r.correct ? "PASS" : "FAIL")
                  << "\n";
    }
    std::cout << std::string(96, '=') << "\n";

    // Amdahl's Law and Scalability Insights
    std::cout << "\n[SCALABILITY & AMDAHL'S LAW INSIGHTS]\n";
    std::cout << " 1. Physical Cores vs Simultaneous Multithreading (SMT):\n";
    std::cout << "    - For thread counts p <= 6 (physical cores), speedup scales near-linearly with high efficiency.\n";
    std::cout << "    - For thread counts p > 6 (hyperthreading / SMT logical cores), speedup continues to increase\n";
    std::cout << "      at a lower marginal rate because sibling threads contend for the same execution pipeline.\n";
    std::cout << " 2. Parallel Efficiency (Amdahl's Law):\n";
    std::cout << "    - Efficiency E(p) = (S(p) / p) * 100%. Peak efficiency is at low thread counts.\n";
    std::cout << "    - As p increases, parallel overhead (thread creation, context switching, memory bus contention)\n";
    std::cout << "      causes efficiency to taper off, as predicted by Amdahl's Law.\n";
    std::cout << " 3. Correctness Verification:\n";
    std::cout << "    - Deterministic seeding (baseSeed + treeIndex) guarantees that parallel execution\n";
    std::cout << "      produces bit-identical Decision Trees to sequential execution across all thread counts.\n";

    // CSV format for report / matplotlib plotting
    std::cout << "\n[REPORT / PLOTTING CSV DATA]\n";
    std::cout << "Threads,ExecutionTime_s,Speedup,Efficiency_pct\n";
    std::cout << "1," << std::fixed << std::setprecision(4) << meanSeqTime << ",1.00,100.0\n";
    for (const auto &r : results)
    {
        std::cout << r.threadCount << ","
                  << std::fixed << std::setprecision(4) << r.meanParTime << ","
                  << std::setprecision(2) << r.speedup << ","
                  << std::setprecision(1) << r.efficiency << "\n";
    }
    std::cout << "------------------------------------------------------------------------\n";
}

// =======================================================================
// EXPERIMENT 2: Dataset Scalability Analysis (Problem Scaling)
// Scales dataset size (10k, 25k, 50k, 70k) with fixed thread count
// Demonstrates Gustafson's Law: larger workloads yield higher speedup
// =======================================================================
void runDatasetScalabilityExperiment(const std::vector<std::string> &datasetPaths,
                                     int num_threads,
                                     int num_trees,
                                     int runs)
{
    std::cout << "\n========================================================================\n";
    std::cout << "       EXPERIMENT 2: DATASET SCALABILITY ANALYSIS (PROBLEM SCALING)     \n";
    std::cout << "          Speedup Across Dataset Sizes (Gustafson's Law Analysis)       \n";
    std::cout << "========================================================================\n";
    std::cout << "Configuration:\n";
    std::cout << "  Fixed Threads: " << num_threads << " (Static Cyclic Round-Robin)\n";
    std::cout << "  Trees: " << num_trees << " | Max Depth: " << MAX_DEPTH << "\n";
    std::cout << "  Runs per dataset: " << runs << "\n";
    std::cout << "  Datasets to benchmark: " << datasetPaths.size() << "\n";

    std::vector<DatasetBenchmarkResult> results;
    for (const auto &path : datasetPaths)
    {
        Data trainData, testData;
        int totalSamples = 0, trainSamples = 0, testSamples = 0;
        if (!loadAndSplitDataset(path, trainData, testData,
                                 totalSamples, trainSamples, testSamples))
        {
            continue;
        }

        std::vector<double> seqTimes, parTimes, seqAccs, parAccs;
        std::cout << "\n--- Benchmarking " << path << " (" << runs << " runs) ---\n";
        for (int r = 0; r < runs; ++r)
        {
            RunResult seq, par;
            if (r % 2 == 0)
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

            std::cout << "  [Run " << (r + 1) << "/" << runs << "] "
                      << "Seq: " << std::fixed << std::setprecision(3) << seq.seconds << "s ("
                      << std::setprecision(2) << seq.accuracy << "%) | "
                      << "Par: " << std::setprecision(3) << par.seconds << "s ("
                      << std::setprecision(2) << par.accuracy << "%) | "
                      << "Speedup: " << std::setprecision(2) << (seq.seconds / par.seconds) << "x\n";
        }

        DatasetBenchmarkResult res;
        res.datasetPath = path;
        res.totalSamples = totalSamples;
        res.trainSamples = trainSamples;
        res.testSamples = testSamples;
        res.numThreads = num_threads;
        res.meanSeqTime = mean(seqTimes);
        res.stddevSeqTime = stddev(seqTimes);
        res.meanParTime = mean(parTimes);
        res.stddevParTime = stddev(parTimes);
        res.speedup = res.meanSeqTime / res.meanParTime;
        res.efficiency = (res.speedup / num_threads) * 100.0;
        res.meanSeqAcc = mean(seqAccs);
        res.meanParAcc = mean(parAccs);

        double maxAccDiff = 0.0;
        for (int i = 0; i < runs; ++i)
        {
            maxAccDiff = std::max(maxAccDiff, std::fabs(seqAccs[i] - parAccs[i]));
        }
        res.correct = (maxAccDiff < 1e-9);
        res.maxAccDiff = maxAccDiff;

        results.push_back(res);
    }

    if (results.size() > 1)
    {
        std::cout << "\n\n";
        std::cout << "================================ MULTI-DATASET SCALABILITY SUMMARY ================================\n";
        std::cout << "Fixed Threads: " << num_threads << " | Trees: " << num_trees << " | Depth: " << MAX_DEPTH << "\n";
        std::cout << std::string(112, '-') << "\n";
        std::cout << std::left  << std::setw(18) << "Dataset"
                  << std::right << std::setw(9)  << "Samples"
                  << std::right << std::setw(17) << "Train / Test"
                  << std::right << std::setw(16) << "Seq Time (Ts)"
                  << std::right << std::setw(16) << "Par Time (Tp)"
                  << std::right << std::setw(12) << "Speedup"
                  << std::right << std::setw(14) << "Efficiency"
                  << std::right << std::setw(14) << "Accuracy"
                  << std::right << std::setw(12) << "Status"
                  << "\n";
        std::cout << std::string(112, '-') << "\n";

        for (const auto &r : results)
        {
            std::string splitInfo = std::to_string(r.trainSamples) + " / " + std::to_string(r.testSamples);
            std::cout << std::left  << std::setw(18) << r.datasetPath
                      << std::right << std::setw(9)  << r.totalSamples
                      << std::right << std::setw(17) << splitInfo
                      << std::right << std::setw(14) << std::fixed << std::setprecision(3) << r.meanSeqTime << " s"
                      << std::right << std::setw(14) << std::fixed << std::setprecision(3) << r.meanParTime << " s"
                      << std::right << std::setw(11) << std::fixed << std::setprecision(2) << r.speedup << "x"
                      << std::right << std::setw(13) << std::fixed << std::setprecision(1) << r.efficiency << "%"
                      << std::right << std::setw(13) << std::fixed << std::setprecision(2) << r.meanParAcc << "%"
                      << std::right << std::setw(12) << (r.correct ? "PASS" : "FAIL")
                      << "\n";
        }
        std::cout << std::string(112, '=') << "\n";

        std::cout << "\n[DATASET SCALABILITY INSIGHTS (GUSTAFSON'S LAW)]\n";
        std::cout << " - As dataset size grows (10k -> 70k), computation time increases while multithreading\n";
        std::cout << "   synchronization overhead remains relatively fixed, leading to higher efficiency and speedup.\n";
    }
}

// =======================================================================
// Main Entry Point
// =======================================================================
int main(int argc, char* argv[])
{
    unsigned int hwThreads = std::thread::hardware_concurrency();

    std::cout << "========================================================================\n";
    std::cout << "      PARALLEL RANDOM FOREST BENCHMARK & SCALABILITY SUITE              \n";
    std::cout << "========================================================================\n";
    std::cout << "CPU Hardware Concurrency: " << hwThreads << " threads detected\n";
    std::cout << "Default Thread Counts   : ";
    for (size_t i = 0; i < THREAD_COUNTS.size(); ++i)
    {
        std::cout << THREAD_COUNTS[i] << (i + 1 < THREAD_COUNTS.size() ? ", " : "\n");
    }

    bool doThreadScaling = RUN_THREAD_SCALING;
    bool doDatasetScaling = RUN_DATASET_SCALING;
    std::string customDataset = "";

    if (argc > 1)
    {
        std::string arg = argv[1];
        if (arg == "--help" || arg == "-h")
        {
            std::cout << "\nUsage:\n";
            std::cout << "  main.exe                : Run full benchmark suite (Thread + Dataset scaling)\n";
            std::cout << "  main.exe --threads      : Run Thread Scalability analysis (p = 1, 2, 4, 6, 8, 12)\n";
            std::cout << "  main.exe --datasets     : Run Dataset Scalability analysis (10k, 25k, 50k, 70k)\n";
            std::cout << "  main.exe --all          : Run both scalability experiments\n";
            std::cout << "  main.exe <dataset.csv>  : Run Thread Scalability on a specific dataset\n";
            return 0;
        }
        else if (arg == "--threads" || arg == "threads" || arg == "-t")
        {
            doThreadScaling = true;
            doDatasetScaling = false;
        }
        else if (arg == "--datasets" || arg == "datasets" || arg == "-d")
        {
            doThreadScaling = false;
            doDatasetScaling = true;
        }
        else if (arg == "--all" || arg == "all" || arg == "-a")
        {
            doThreadScaling = true;
            doDatasetScaling = true;
        }
        else
        {
            // Custom dataset specified
            customDataset = arg;
            doThreadScaling = true;
            doDatasetScaling = false;
        }
    }

    // Run Experiment 1: Thread Scalability (Strong Scaling)
    if (doThreadScaling)
    {
        std::string targetDataset = customDataset.empty() ? DEFAULT_THREAD_SCALING_DATASET : customDataset;
        runThreadScalabilityExperiment(targetDataset, THREAD_COUNTS, NUM_TREES, RUNS);
    }

    // Run Experiment 2: Dataset Scalability (Problem Scaling)
    if (doDatasetScaling)
    {
        runDatasetScalabilityExperiment(DATASET_PATHS, DATASET_SCALING_THREADS, NUM_TREES, RUNS);
    }

    std::cout << "\nBenchmark complete.\n";
    return 0;
}
