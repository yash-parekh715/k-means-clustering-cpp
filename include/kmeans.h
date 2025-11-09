#ifndef KMEANS_H
#define KMEANS_H

#include <vector>
#include <string>

class KMeans
{
private:
  int k;
  int max_iters;
  double tolerance;
  std::vector<std::vector<double>> centroids;

  double euclideanDistance(const std::vector<double> &a, const std::vector<double> &b);
  std::vector<double> computeCentroid(const std::vector<std::vector<double>> &cluster);

public:
  KMeans(int clusters, int iterations = 100, double tol = 1e-4);
  void fit(const std::vector<std::vector<double>> &data);
  std::vector<int> predict(const std::vector<std::vector<double>> &data);
  void saveResults(const std::vector<int> &labels, const std::string &outputFile);
};

#endif
