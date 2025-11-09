#include "../include/kmeans.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

using namespace std;

// Load numeric audio features from Spotify CSV
vector<vector<double>> loadCSV(const string &filename)
{
  ifstream file(filename);
  vector<vector<double>> data;
  string line;
  getline(file, line); // skip header

  while (getline(file, line))
  {
    stringstream ss(line);
    vector<double> row;
    string value;
    int colIndex = 0;
    // Adjust column indices according to your CSV layout
    while (getline(ss, value, ','))
    {
      try
      {
        // Example: select numeric columns only (you can adjust as needed)
        if (colIndex >= 10 && colIndex <= 21)
          row.push_back(stod(value));
      }
      catch (...)
      {
        // Handle non-numeric or missing entries
        row.push_back(0.0);
      }
      colIndex++;
    }
    if (!row.empty())
      data.push_back(row);
  }
  cout << "Loaded " << data.size() << " rows with " << data[0].size() << " features." << endl;
  return data;
}

void saveFeaturesWithLabels(const std::vector<std::vector<double>> &data,
                            const std::vector<int> &labels,
                            const std::string &outpath)
{
  std::ofstream out(outpath);
  if (!out.is_open())
  {
    std::cerr << "Failed to open " << outpath << " for writing.\n";
    return;
  }

  // Write header: F0,F1,...,F{n-1},Cluster
  int nfeat = data[0].size();
  for (int j = 0; j < nfeat; ++j)
  {
    out << "F" << j << ",";
  }
  out << "Cluster\n";

  // Write rows
  out << std::fixed << std::setprecision(6);
  for (size_t i = 0; i < data.size(); ++i)
  {
    for (int j = 0; j < nfeat; ++j)
    {
      out << data[i][j] << ",";
    }
    out << labels[i] << "\n";
  }

  out.close();
  std::cout << "Saved features + labels to: " << outpath << std::endl;
}

int main()
{
  string filename = "../data/spotify.csv";
  int k = 5; // number of clusters

  vector<vector<double>> data = loadCSV(filename);

  KMeans kmeans(k, 100, 1e-4);
  kmeans.fit(data);

  vector<int> labels = kmeans.predict(data);
  // kmeans.saveResults(labels, "../data/spotify_features_and_labels.csv");
  // after training KMeans and obtaining `labels` and `data`
  saveFeaturesWithLabels(data, labels, "../data/spotify_features_and_labels.csv");

  cout << "K-Means clustering completed successfully!" << endl;
  return 0;
}
