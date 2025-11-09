#include "../include/kmeans.h"
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <fstream>
#include <iostream>

using namespace std;

KMeans::KMeans(int clusters, int iterations, double tol)
{
  k = clusters;
  max_iters = iterations;
  tolerance = tol;
  srand(time(0));
}

double KMeans::euclideanDistance(const vector<double> &a, const vector<double> &b)
{
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
    sum += pow(a[i] - b[i], 2);
  return sqrt(sum);
}

vector<double> KMeans::computeCentroid(const vector<vector<double>> &cluster)
{
  int n_features = cluster[0].size();
  vector<double> centroid(n_features, 0.0);
  for (auto &point : cluster)
    for (int i = 0; i < n_features; ++i)
      centroid[i] += point[i];
  for (int i = 0; i < n_features; ++i)
    centroid[i] /= cluster.size();
  return centroid;
}

void KMeans::fit(const vector<vector<double>> &data)
{
  int n_samples = data.size();
  int n_features = data[0].size();

  // Step 1: Randomly initialize centroids
  centroids.clear();
  for (int i = 0; i < k; ++i)
  {
    int randIndex = rand() % n_samples;
    centroids.push_back(data[randIndex]);
  }

  vector<int> labels(n_samples);
  for (int iter = 0; iter < max_iters; ++iter)
  {
    // Step 2: Assign points to nearest centroid
    for (int i = 0; i < n_samples; ++i)
    {
      double minDist = numeric_limits<double>::max();
      int cluster = 0;
      for (int j = 0; j < k; ++j)
      {
        double dist = euclideanDistance(data[i], centroids[j]);
        if (dist < minDist)
        {
          minDist = dist;
          cluster = j;
        }
      }
      labels[i] = cluster;
    }

    // Step 3: Recompute centroids
    vector<vector<vector<double>>> clusters(k);
    for (int i = 0; i < n_samples; ++i)
      clusters[labels[i]].push_back(data[i]);

    vector<vector<double>> newCentroids(k);
    for (int j = 0; j < k; ++j)
    {
      if (!clusters[j].empty())
        newCentroids[j] = computeCentroid(clusters[j]);
      else
        newCentroids[j] = centroids[j]; // avoid empty cluster
    }

    // Step 4: Check for convergence
    double diff = 0.0;
    for (int j = 0; j < k; ++j)
      diff += euclideanDistance(centroids[j], newCentroids[j]);

    centroids = newCentroids;

    cout << "Iteration " << iter + 1 << " completed. Centroid shift: " << diff << endl;

    if (diff < tolerance)
    {
      cout << "Converged after " << iter + 1 << " iterations.\n";
      break;
    }
  }

  cout << "Training complete.\n";
}

vector<int> KMeans::predict(const vector<vector<double>> &data)
{
  vector<int> labels(data.size());
  for (int i = 0; i < data.size(); ++i)
  {
    double minDist = numeric_limits<double>::max();
    int cluster = 0;
    for (int j = 0; j < k; ++j)
    {
      double dist = euclideanDistance(data[i], centroids[j]);
      if (dist < minDist)
      {
        minDist = dist;
        cluster = j;
      }
    }
    labels[i] = cluster;
  }
  return labels;
}

void KMeans::saveResults(const vector<int> &labels, const string &outputFile)
{
  ofstream out(outputFile);
  if (!out.is_open())
  {
    cerr << "Error writing to " << outputFile << endl;
    return;
  }
  for (int i = 0; i < labels.size(); ++i)
    out << labels[i] << "\n";
  out.close();
  cout << "Cluster labels saved to " << outputFile << endl;
}
