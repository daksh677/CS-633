#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <limits>

using namespace std;

const int NX = 64, NY = 64, NZ = 96, NT = 7;
const string input_file = "data_64_64_96_7.txt";

// 6-connected neighbor offsets
const int dx6[6] = {1, -1, 0, 0, 0, 0};
const int dy6[6] = {0, 0, 1, -1, 0, 0};
const int dz6[6] = {0, 0, 0, 0, 1, -1};

bool isLocalMin(const vector<vector<vector<vector<double>>>>& data, int x, int y, int z, int t) {
    double val = data[x][y][z][t];
    for (int i = 0; i < 6; i++) {
        int nx = x + dx6[i];
        int ny = y + dy6[i];
        int nz = z + dz6[i];
        if (nx >= 0 && nx < NX && ny >= 0 && ny < NY && nz >= 0 && nz < NZ) {
            if (data[nx][ny][nz][t] <= val)
                return false;
        }
    }
    return true;
}

bool isLocalMax(const vector<vector<vector<vector<double>>>>& data, int x, int y, int z, int t) {
    double val = data[x][y][z][t];
    for (int i = 0; i < 6; i++) {
        int nx = x + dx6[i];
        int ny = y + dy6[i];
        int nz = z + dz6[i];
        if (nx >= 0 && nx < NX && ny >= 0 && ny < NY && nz >= 0 && nz < NZ) {
            if (data[nx][ny][nz][t] >= val)
                return false;
        }
    }
    return true;
}

int main() {
    ifstream infile(input_file);
    if (!infile) {
        cerr << "Error: Cannot open file!" << endl;
        return 1;
    }

    ofstream outfile("output_log.txt");
    if (!outfile) {
        cerr << "Error: Cannot create output_log.txt!" << endl;
        return 1;
    }

    // Create a 3D vector with dimensions NX x NY x NZ
    vector<vector<vector<vector<double>>>> data(NX, vector<vector<vector<double>>>(NY, vector<vector<double>>(NZ, vector<double>(NT))));

    // Read one number per line and ignore any further numbers on the same line.
    string line;
    for (int z = 0; z < NZ; z++) {
        for (int y = 0; y < NY; y++) {
            for (int x = 0; x < NX; x++) {
                if (!getline(infile, line)) {
                    cerr << "Error: Not enough lines in file." << endl;
                    return 1;
                }
                istringstream iss(line);
                for(int t = 0; t < NT; t++) {
                    if (!(iss >> data[x][y][z][t])) {
                        cerr << "Error: Not enough numbers in line." << endl;
                        return 1;
                    }
                }
                // Any additional numbers on the line are ignored.
            }
        }
    }
    infile.close();

    // Process each grid point and write detailed debug info to the output file.
    for(int t = 0; t < NT; t++) {
        outfile << "Time step " << t << ":\n";
        int localMinCount = 0, localMaxCount = 0;
        double globalMin = numeric_limits<double>::max();
        double globalMax = numeric_limits<double>::lowest();
        for (int z = 0; z < NZ; z++) {
            for (int y = 0; y < NY; y++) {
                for (int x = 0; x < NX; x++) {
                    double value = data[x][y][z][t];
                    outfile << "Processing (" << x << ", " << y << ", " << z << "): " << value;

                    bool isMin = isLocalMin(data, x, y, z, t);
                    bool isMax = isLocalMax(data, x, y, z, t);

                    if (isMin) {
                        outfile << " --> Local MIN";
                        localMinCount++;
                    }
                    if (isMax) {
                        outfile << " --> Local MAX";
                        localMaxCount++;
                    }

                    if (value < globalMin) globalMin = value;
                    if (value > globalMax) globalMax = value;

                    outfile << "\n";
                }
            }
        }

        cout << "Local Min Count: " << localMinCount << endl;
        cout << "Local Max Count: " << localMaxCount << endl;
        cout << "Global Min: " << globalMin << endl;
        cout << "Global Max: " << globalMax << endl;

        outfile << "\nSUMMARY:\n";
        outfile << "Local Min Count: " << localMinCount << "\n";
        outfile << "Local Max Count: " << localMaxCount << "\n";
        outfile << "Global Min: " << globalMin << "\n";
        outfile << "Global Max: " << globalMax << "\n";
    }

    outfile.close();
    return 0;
}