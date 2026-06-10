#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <string.h>

#define TAG_X_LEFT 0
#define TAG_X_RIGHT 1
#define TAG_Y_DOWN 2
#define TAG_Y_UP 3
#define TAG_Z_BACK 4
#define TAG_Z_FRONT 5

// Structure to hold boundary extremum points
typedef struct {
    int x, y, z, t;
    float val;
} ExtremumPoint;

// Check if a point is a local extremum within the local domain
void check_local_extrema(float ****data, int nx_local, int ny_local, int nz_local, int nc,
                        int ****is_min_local, int ****is_max_local,
                        ExtremumPoint **boundary_min, ExtremumPoint **boundary_max,
                        int *boundary_min_count, int *boundary_max_count,
                        int ix, int iy, int iz, int px, int py, int pz) {
    *boundary_min_count = 0;
    *boundary_max_count = 0;

    // First pass: count boundary extrema to allocate arrays
    for (int t = 0; t < nc; t++) {
        for (int z = 0; z < nz_local; z++) {
            for (int y = 0; y < ny_local; y++) {
                for (int x = 0; x < nx_local; x++) {
                    float val = data[z][y][x][t];
                    int min = 1, max = 1;

                    // Check left
                    if (x > 0 && val >= data[z][y][x-1][t]) min = 0;
                    if (x > 0 && val <= data[z][y][x-1][t]) max = 0;
                    // Check right
                    if (x < nx_local-1 && val >= data[z][y][x+1][t]) min = 0;
                    if (x < nx_local-1 && val <= data[z][y][x+1][t]) max = 0;
                    // Check down
                    if (y > 0 && val >= data[z][y-1][x][t]) min = 0;
                    if (y > 0 && val <= data[z][y-1][x][t]) max = 0;
                    // Check up
                    if (y < ny_local-1 && val >= data[z][y+1][x][t]) min = 0;
                    if (y < ny_local-1 && val <= data[z][y+1][x][t]) max = 0;
                    // Check back
                    if (z > 0 && val >= data[z-1][y][x][t]) min = 0;
                    if (z > 0 && val <= data[z-1][y][x][t]) max = 0;
                    // Check front
                    if (z < nz_local-1 && val >= data[z+1][y][x][t]) min = 0;
                    if (z < nz_local-1 && val <= data[z+1][y][x][t]) max = 0;

                    is_min_local[z][y][x][t] = min;
                    is_max_local[z][y][x][t] = max;

                    // Check if point is on boundary and an extremum
                    if (min || max) {
                        if ((x == 0 && ix > 0) || (x == nx_local-1 && ix < px-1) ||
                            (y == 0 && iy > 0) || (y == ny_local-1 && iy < py-1) ||
                            (z == 0 && iz > 0) || (z == nz_local-1 && iz < pz-1)) {
                            if (min) (*boundary_min_count)++;
                            if (max) (*boundary_max_count)++;
                        }
                    }
                }
            }
        }
    }

    // Allocate arrays for boundary extrema with safety check
    *boundary_min = (*boundary_min_count > 0) ? (ExtremumPoint *)malloc(*boundary_min_count * sizeof(ExtremumPoint)) : NULL;
    *boundary_max = (*boundary_max_count > 0) ? (ExtremumPoint *)malloc(*boundary_max_count * sizeof(ExtremumPoint)) : NULL;
    if ((*boundary_min_count > 0 && !*boundary_min) || (*boundary_max_count > 0 && !*boundary_max)) {
        fprintf(stderr, "Rank %d: Memory allocation failed for boundary extrema\n", MPI_Comm_rank(MPI_COMM_WORLD, &(int){0}));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int min_idx = 0, max_idx = 0;

    // Second pass: store boundary extrema
    for (int t = 0; t < nc; t++) {
        for (int z = 0; z < nz_local; z++) {
            for (int y = 0; y < ny_local; y++) {
                for (int x = 0; x < nx_local; x++) {
                    if (is_min_local[z][y][x][t] || is_max_local[z][y][x][t]) {
                        if (x == 0 && ix > 0) {
                            if (is_min_local[z][y][x][t] && min_idx < *boundary_min_count) {
                                (*boundary_min)[min_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                            if (is_max_local[z][y][x][t] && max_idx < *boundary_max_count) {
                                (*boundary_max)[max_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                        }
                        if (x == nx_local-1 && ix < px-1) {
                            if (is_min_local[z][y][x][t] && min_idx < *boundary_min_count) {
                                (*boundary_min)[min_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                            if (is_max_local[z][y][x][t] && max_idx < *boundary_max_count) {
                                (*boundary_max)[max_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                        }
                        if (y == 0 && iy > 0) {
                            if (is_min_local[z][y][x][t] && min_idx < *boundary_min_count) {
                                (*boundary_min)[min_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                            if (is_max_local[z][y][x][t] && max_idx < *boundary_max_count) {
                                (*boundary_max)[max_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                        }
                        if (y == ny_local-1 && iy < py-1) {
                            if (is_min_local[z][y][x][t] && min_idx < *boundary_min_count) {
                                (*boundary_min)[min_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                            if (is_max_local[z][y][x][t] && max_idx < *boundary_max_count) {
                                (*boundary_max)[max_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                        }
                        if (z == 0 && iz > 0) {
                            if (is_min_local[z][y][x][t] && min_idx < *boundary_min_count) {
                                (*boundary_min)[min_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                            if (is_max_local[z][y][x][t] && max_idx < *boundary_max_count) {
                                (*boundary_max)[max_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                        }
                        if (z == nz_local-1 && iz < pz-1) {
                            if (is_min_local[z][y][x][t] && min_idx < *boundary_min_count) {
                                (*boundary_min)[min_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                            if (is_max_local[z][y][x][t] && max_idx < *boundary_max_count) {
                                (*boundary_max)[max_idx++] = (ExtremumPoint){x, y, z, t, data[z][y][x][t]};
                            }
                        }
                    }
                }
            }
        }
    }

    // Verify counts
    if (min_idx != *boundary_min_count || max_idx != *boundary_max_count) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        fprintf(stderr, "Rank %d: Boundary extrema count mismatch: min_idx=%d, min_count=%d, max_idx=%d, max_count=%d\n",
                rank, min_idx, *boundary_min_count, max_idx, *boundary_max_count);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// Pack boundary data for halo exchange
void pack_boundary_data(float ****data, int nx_local, int ny_local, int nz_local, int nc,
                       int ix, int iy, int iz, int px, int py, int pz,
                       float *send_right, int *send_right_count,
                       float *send_left, int *send_left_count,
                       float *send_up, int *send_up_count,
                       float *send_down, int *send_down_count,
                       float *send_front, int *send_front_count,
                       float *send_back, int *send_back_count) {
    *send_right_count = *send_left_count = *send_up_count = 0;
    *send_down_count = *send_front_count = *send_back_count = 0;

    if (ix < px-1) {
        for (int z = 0; z < nz_local; z++)
            for (int y = 0; y < ny_local; y++)
                for (int t = 0; t < nc; t++)
                    send_right[(*send_right_count)++] = data[z][y][nx_local-1][t];
    }
    if (ix > 0) {
        for (int z = 0; z < nz_local; z++)
            for (int y = 0; y < ny_local; y++)
                for (int t = 0; t < nc; t++)
                    send_left[(*send_left_count)++] = data[z][y][0][t];
    }
    if (iy < py-1) {
        for (int z = 0; z < nz_local; z++)
            for (int x = 0; x < nx_local; x++)
                for (int t = 0; t < nc; t++)
                    send_up[(*send_up_count)++] = data[z][ny_local-1][x][t];
    }
    if (iy > 0) {
        for (int z = 0; z < nz_local; z++)
            for (int x = 0; x < nx_local; x++)
                for (int t = 0; t < nc; t++)
                    send_down[(*send_down_count)++] = data[z][0][x][t];
    }
    if (iz < pz-1) {
        for (int y = 0; y < ny_local; y++)
            for (int x = 0; x < nx_local; x++)
                for (int t = 0; t < nc; t++)
                    send_front[(*send_front_count)++] = data[nz_local-1][y][x][t];
    }
    if (iz > 0) {
        for (int y = 0; y < ny_local; y++)
            for (int x = 0; x < nx_local; x++)
                for (int t = 0; t < nc; t++)
                    send_back[(*send_back_count)++] = data[0][y][x][t];
    }
}

// Confirm boundary extrema with halo data
void confirm_boundary_extrema(float ****data, float ***halo_left, float ***halo_right,
                             float ***halo_down, float ***halo_up, float ***halo_back,
                             float ***halo_front, int nx_local, int ny_local, int nz_local,
                             int nc, int ix, int iy, int iz, int px, int py, int pz,
                             ExtremumPoint *boundary_min, int boundary_min_count,
                             ExtremumPoint *boundary_max, int boundary_max_count,
                             int ****is_min_local, int ****is_max_local,
                             int *count_min_local, int *count_max_local) {
    // Count internal extrema with safety checks
    for (int t = 0; t < nc; t++) {
        for (int z = 0; z < nz_local; z++) {
            for (int y = 0; y < ny_local; y++) {
                for (int x = 0; x < nx_local; x++) {
                    if (!is_min_local[z][y][x] || !is_max_local[z][y][x]) {
                        int rank;
                        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                        fprintf(stderr, "Rank %d: Invalid is_min_local/is_max_local at z=%d, y=%d, x=%d\n", rank, z, y, x);
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }
                    int min = is_min_local[z][y][x][t];
                    int max = is_max_local[z][y][x][t];
                    // Skip boundary points
                    if (min && !(x == 0 && ix > 0) && !(x == nx_local-1 && ix < px-1) &&
                        !(y == 0 && iy > 0) && !(y == ny_local-1 && iy < py-1) &&
                        !(z == 0 && iz > 0) && !(z == nz_local-1 && iz < pz-1)) {
                        count_min_local[t]++;
                    }
                    if (max && !(x == 0 && ix > 0) && !(x == nx_local-1 && ix < px-1) &&
                        !(y == 0 && iy > 0) && !(y == ny_local-1 && iy < py-1) &&
                        !(z == 0 && iz > 0) && !(z == nz_local-1 && iz < pz-1)) {
                        count_max_local[t]++;
                    }
                }
            }
        }
    }

    // Confirm boundary minima
    for (int i = 0; i < boundary_min_count; i++) {
        int x = boundary_min[i].x;
        int y = boundary_min[i].y;
        int z = boundary_min[i].z;
        int t = boundary_min[i].t;
        float val = boundary_min[i].val;
        int min = 1;

        // Validate indices
        if (x < 0 || x >= nx_local || y < 0 || y >= ny_local || z < 0 || z >= nz_local || t < 0 || t >= nc) {
            int rank;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            fprintf(stderr, "Rank %d: Invalid boundary_min index at i=%d: x=%d, y=%d, z=%d, t=%d\n", rank, i, x, y, z, t);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (x == 0 && ix > 0 && halo_left[z][y] && val >= halo_left[z][y][t]) min = 0;
        if (x == nx_local-1 && ix < px-1 && halo_right[z][y] && val >= halo_right[z][y][t]) min = 0;
        if (y == 0 && iy > 0 && halo_down[z][x] && val >= halo_down[z][x][t]) min = 0;
        if (y == ny_local-1 && iy < py-1 && halo_up[z][x] && val >= halo_up[z][x][t]) min = 0;
        if (z == 0 && iz > 0 && halo_back[y][x] && val >= halo_back[y][x][t]) min = 0;
        if (z == nz_local-1 && iz < pz-1 && halo_front[y][x] && val >= halo_front[y][x][t]) min = 0;

        if (min) count_min_local[t]++;
    }

    // Confirm boundary maxima
    for (int i = 0; i < boundary_max_count; i++) {
        int x = boundary_max[i].x;
        int y = boundary_max[i].y;
        int z = boundary_max[i].z;
        int t = boundary_max[i].t;
        float val = boundary_max[i].val;
        int max = 1;

        // Validate indices
        if (x < 0 || x >= nx_local || y < 0 || y >= ny_local || z < 0 || z >= nz_local || t < 0 || t >= nc) {
            int rank;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            fprintf(stderr, "Rank %d: Invalid boundary_max index at i=%d: x=%d, y=%d, z=%d, t=%d\n", rank, i, x, y, z, t);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (x == 0 && ix > 0 && halo_left[z][y] && val <= halo_left[z][y][t]) max = 0;
        if (x == nx_local-1 && ix < px-1 && halo_right[z][y] && val <= halo_right[z][y][t]) max = 0;
        if (y == 0 && iy > 0 && halo_down[z][x] && val <= halo_down[z][x][t]) max = 0;
        if (y == ny_local-1 && iy < py-1 && halo_up[z][x] && val <= halo_up[z][x][t]) max = 0;
        if (z == 0 && iz > 0 && halo_back[y][x] && val <= halo_back[y][x][t]) max = 0;
        if (z == nz_local-1 && iz < pz-1 && halo_front[y][x] && val <= halo_front[y][x][t]) max = 0;

        if (max) count_max_local[t]++;
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 10) {
        if (rank == 0) printf("Usage: %s dataset px py pz nx ny nz nc output\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    char *dataset = argv[1];
    int px = atoi(argv[2]);
    int py = atoi(argv[3]);
    int pz = atoi(argv[4]);
    int nx = atoi(argv[5]);
    int ny = atoi(argv[6]);
    int nz = atoi(argv[7]);
    int nc = atoi(argv[8]);
    char *output_file = argv[9];

    if (size != px * py * pz) {
        if (rank == 0) printf("Error: size != px * py * pz\n");
        MPI_Finalize();
        return 1;
    }

    // Validate input parameters
    if (px <= 0 || py <= 0 || pz <= 0 || nx <= 0 || ny <= 0 || nz <= 0 || nc <= 0) {
        if (rank == 0) printf("Error: Invalid input parameters\n");
        MPI_Finalize();
        return 1;
    }

    // Compute process coordinates
    int iz = rank / (px * py);
    int iy = (rank / px) % py;
    int ix = rank % px;

    // Compute local grid sizes (assuming divisibility)
    int nx_local = nx / px;
    int ny_local = ny / py;
    int nz_local = nz / pz;

    // Verify divisibility
    if (nx % px != 0 || ny % py != 0 || nz % pz != 0) {
        if (rank == 0) printf("Error: Grid dimensions must be divisible by process counts\n");
        MPI_Finalize();
        return 1;
    }

    // Compute global start indices
    int x_start = ix * nx_local;
    int y_start = iy * ny_local;
    int z_start = iz * nz_local;

    // Allocate local data
    float ****local_data = (float ****)malloc(nz_local * sizeof(float ***));
    if (!local_data) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate local_data\n", rank);
        MPI_Finalize();
        return 1;
    }
    for (int z = 0; z < nz_local; z++) {
        local_data[z] = (float ***)malloc(ny_local * sizeof(float **));
        if (!local_data[z]) {
            if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate local_data[z]\n", rank);
            MPI_Finalize();
            return 1;
        }
        for (int y = 0; y < ny_local; y++) {
            local_data[z][y] = (float **)malloc(nx_local * sizeof(float *));
            if (!local_data[z][y]) {
                if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate local_data[z][y]\n", rank);
                MPI_Finalize();
                return 1;
            }
            for (int x = 0; x < nx_local; x++) {
                local_data[z][y][x] = (float *)malloc(nc * sizeof(float));
                if (!local_data[z][y][x]) {
                    if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate local_data[z][y][x]\n", rank);
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    // Parallel independent I/O
    double t0 = MPI_Wtime();
    FILE *fp = fopen(dataset, "rb");
    if (!fp) {
        if (rank == 0) printf("Error opening file %s\n", dataset);
        MPI_Finalize();
        return 1;
    }
    for (int z = 0; z < nz_local; z++) {
        int z_global = z_start + z;
        for (int y = 0; y < ny_local; y++) {
            int y_global = y_start + y;
            for (int x = 0; x < nx_local; x++) {
                int x_global = x_start + x;
                long long point_index = (long long)z_global * ny * nx + y_global * nx + x_global;
                long long offset = point_index * nc * sizeof(float);
                if (fseek(fp, offset, SEEK_SET) != 0) {
                    if (rank == 0) fprintf(stderr, "Rank %d: fseek failed at offset %lld\n", rank, offset);
                    fclose(fp);
                    MPI_Finalize();
                    return 1;
                }
                if (fread(local_data[z][y][x], sizeof(float), nc, fp) != (size_t)nc) {
                    if (rank == 0) fprintf(stderr, "Rank %d: fread failed at z=%d, y=%d, x=%d\n", rank, z, y, x);
                    fclose(fp);
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }
    fclose(fp);
    double t1 = MPI_Wtime();

    // Compute local min/max per time step
    float *local_min = (float *)malloc(nc * sizeof(float));
    float *local_max = (float *)malloc(nc * sizeof(float));
    if (!local_min || !local_max) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate local_min/max\n", rank);
        MPI_Finalize();
        return 1;
    }
    for (int t = 0; t < nc; t++) {
        local_min[t] = FLT_MAX;
        local_max[t] = -FLT_MAX;
        for (int z = 0; z < nz_local; z++)
            for (int y = 0; y < ny_local; y++)
                for (int x = 0; x < nx_local; x++) {
                    float val = local_data[z][y][x][t];
                    if (val < local_min[t]) local_min[t] = val;
                    if (val > local_max[t]) local_max[t] = val;
                }
    }

    // Allocate arrays to track local extrema
    int ****is_min_local = (int ****)malloc(nz_local * sizeof(int ***));
    int ****is_max_local = (int ****)malloc(nz_local * sizeof(int ***));
    if (!is_min_local || !is_max_local) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate is_min_local/is_max_local\n", rank);
        MPI_Finalize();
        return 1;
    }
    for (int z = 0; z < nz_local; z++) {
        is_min_local[z] = (int ***)malloc(ny_local * sizeof(int **));
        is_max_local[z] = (int ***)malloc(ny_local * sizeof(int **));
        if (!is_min_local[z] || !is_max_local[z]) {
            if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate is_min_local/is_max_local[z]\n", rank);
            MPI_Finalize();
            return 1;
        }
        for (int y = 0; y < ny_local; y++) {
            is_min_local[z][y] = (int **)malloc(nx_local * sizeof(int *));
            is_max_local[z][y] = (int **)malloc(nx_local * sizeof(int *));
            if (!is_min_local[z][y] || !is_max_local[z][y]) {
                if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate is_min_local/is_max_local[z][y]\n", rank);
                MPI_Finalize();
                return 1;
            }
            for (int x = 0; x < nx_local; x++) {
                is_min_local[z][y][x] = (int *)calloc(nc, sizeof(int));
                is_max_local[z][y][x] = (int *)calloc(nc, sizeof(int));
                if (!is_min_local[z][y][x] || !is_max_local[z][y][x]) {
                    if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate is_min_local/is_max_local[z][y][x]\n", rank);
                    MPI_Finalize();
                    return 1;
                }
            }
        }
    }

    // Identify boundary extrema
    ExtremumPoint *boundary_min = NULL, *boundary_max = NULL;
    int boundary_min_count = 0, boundary_max_count = 0;
    check_local_extrema(local_data, nx_local, ny_local, nz_local, nc,
                        is_min_local, is_max_local, &boundary_min, &boundary_max,
                        &boundary_min_count, &boundary_max_count, ix, iy, iz, px, py, pz);

    // Allocate halo arrays
    float ***halo_left = (float ***)malloc(nz_local * sizeof(float **));
    float ***halo_right = (float ***)malloc(nz_local * sizeof(float **));
    if (!halo_left || !halo_right) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_left/halo_right\n", rank);
        MPI_Finalize();
        return 1;
    }
    for (int z = 0; z < nz_local; z++) {
        halo_left[z] = (float **)malloc(ny_local * sizeof(float *));
        halo_right[z] = (float **)malloc(ny_local * sizeof(float *));
        if (!halo_left[z] || !halo_right[z]) {
            if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_left/halo_right[z]\n", rank);
            MPI_Finalize();
            return 1;
        }
        for (int y = 0; y < ny_local; y++) {
            halo_left[z][y] = (float *)calloc(nc, sizeof(float)); // Initialize to 0
            halo_right[z][y] = (float *)calloc(nc, sizeof(float));
            if (!halo_left[z][y] || !halo_right[z][y]) {
                if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_left/halo_right[z][y]\n", rank);
                MPI_Finalize();
                return 1;
            }
        }
    }
    float ***halo_down = (float ***)malloc(nz_local * sizeof(float **));
    float ***halo_up = (float ***)malloc(nz_local * sizeof(float **));
    if (!halo_down || !halo_up) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_down/halo_up\n", rank);
        MPI_Finalize();
        return 1;
    }
    for (int z = 0; z < nz_local; z++) {
        halo_down[z] = (float **)malloc(nx_local * sizeof(float *));
        halo_up[z] = (float **)malloc(nx_local * sizeof(float *));
        if (!halo_down[z] || !halo_up[z]) {
            if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_down/halo_up[z]\n", rank);
            MPI_Finalize();
            return 1;
        }
        for (int x = 0; x < nx_local; x++) {
            halo_down[z][x] = (float *)calloc(nc, sizeof(float));
            halo_up[z][x] = (float *)calloc(nc, sizeof(float));
            if (!halo_down[z][x] || !halo_up[z][x]) {
                if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_down/halo_up[z][x]\n", rank);
                MPI_Finalize();
                return 1;
            }
        }
    }
    float ***halo_back = (float ***)malloc(ny_local * sizeof(float **));
    float ***halo_front = (float ***)malloc(ny_local * sizeof(float **));
    if (!halo_back || !halo_front) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_back/halo_front\n", rank);
        MPI_Finalize();
        return 1;
    }
    for (int y = 0; y < ny_local; y++) {
        halo_back[y] = (float **)malloc(nx_local * sizeof(float *));
        halo_front[y] = (float **)malloc(nx_local * sizeof(float *));
        if (!halo_back[y] || !halo_front[y]) {
            if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_back/halo_front[y]\n", rank);
            MPI_Finalize();
            return 1;
        }
        for (int x = 0; x < nx_local; x++) {
            halo_back[y][x] = (float *)calloc(nc, sizeof(float));
            halo_front[y][x] = (float *)calloc(nc, sizeof(float));
            if (!halo_back[y][x] || !halo_front[y][x]) {
                if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo_back/halo_front[y][x]\n", rank);
                MPI_Finalize();
                return 1;
            }
        }
    }

    // Allocate buffers for halo exchange
    float *send_right = (float *)malloc(nz_local * ny_local * nc * sizeof(float));
    float *recv_left = (float *)malloc(nz_local * ny_local * nc * sizeof(float));
    float *send_left = (float *)malloc(nz_local * ny_local * nc * sizeof(float));
    float *recv_right = (float *)malloc(nz_local * ny_local * nc * sizeof(float));
    float *send_up = (float *)malloc(nz_local * nx_local * nc * sizeof(float));
    float *recv_down = (float *)malloc(nz_local * nx_local * nc * sizeof(float));
    float *send_down = (float *)malloc(nz_local * nx_local * nc * sizeof(float));
    float *recv_up = (float *)malloc(nz_local * nx_local * nc * sizeof(float));
    float *send_front = (float *)malloc(ny_local * nx_local * nc * sizeof(float));
    float *recv_back = (float *)malloc(ny_local * nx_local * nc * sizeof(float));
    float *send_back = (float *)malloc(ny_local * nx_local * nc * sizeof(float));
    float *recv_front = (float *)malloc(ny_local * nx_local * nc * sizeof(float));
    if (!send_right || !recv_left || !send_left || !recv_right ||
        !send_up || !recv_down || !send_down || !recv_up ||
        !send_front || !recv_back || !send_back || !recv_front) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate halo buffers\n", rank);
        MPI_Finalize();
        return 1;
    }
    // Initialize buffers
    memset(recv_left, 0, nz_local * ny_local * nc * sizeof(float));
    memset(recv_right, 0, nz_local * ny_local * nc * sizeof(float));
    memset(recv_down, 0, nz_local * nx_local * nc * sizeof(float));
    memset(recv_up, 0, nz_local * nx_local * nc * sizeof(float));
    memset(recv_back, 0, ny_local * nx_local * nc * sizeof(float));
    memset(recv_front, 0, ny_local * nx_local * nc * sizeof(float));

    // Neighbor ranks
    int left = (ix > 0) ? rank - 1 : MPI_PROC_NULL;
    int right = (ix < px-1) ? rank + 1 : MPI_PROC_NULL;
    int down = (iy > 0) ? rank - px : MPI_PROC_NULL;
    int up = (iy < py-1) ? rank + px : MPI_PROC_NULL;
    int back = (iz > 0) ? rank - px * py : MPI_PROC_NULL;
    int front = (iz < pz-1) ? rank + px * py : MPI_PROC_NULL;

    // Pack boundary data
    int send_right_count = 0, send_left_count = 0, send_up_count = 0;
    int send_down_count = 0, send_front_count = 0, send_back_count = 0;
    pack_boundary_data(local_data, nx_local, ny_local, nz_local, nc,
                      ix, iy, iz, px, py, pz,
                      send_right, &send_right_count,
                      send_left, &send_left_count,
                      send_up, &send_up_count,
                      send_down, &send_down_count,
                      send_front, &send_front_count,
                      send_back, &send_back_count);

    // Non-blocking halo exchange
    MPI_Request requests[12];
    int req_idx = 0;

    // X-direction
    if (right != MPI_PROC_NULL && send_right_count > 0)
        MPI_Isend(send_right, send_right_count, MPI_FLOAT, right, TAG_X_RIGHT, MPI_COMM_WORLD, &requests[req_idx++]);
    if (left != MPI_PROC_NULL)
        MPI_Irecv(recv_left, nz_local * ny_local * nc, MPI_FLOAT, left, TAG_X_RIGHT, MPI_COMM_WORLD, &requests[req_idx++]);
    if (left != MPI_PROC_NULL && send_left_count > 0)
        MPI_Isend(send_left, send_left_count, MPI_FLOAT, left, TAG_X_LEFT, MPI_COMM_WORLD, &requests[req_idx++]);
    if (right != MPI_PROC_NULL)
        MPI_Irecv(recv_right, nz_local * ny_local * nc, MPI_FLOAT, right, TAG_X_LEFT, MPI_COMM_WORLD, &requests[req_idx++]);

    // Y-direction
    if (up != MPI_PROC_NULL && send_up_count > 0)
        MPI_Isend(send_up, send_up_count, MPI_FLOAT, up, TAG_Y_UP, MPI_COMM_WORLD, &requests[req_idx++]);
    if (down != MPI_PROC_NULL)
        MPI_Irecv(recv_down, nz_local * nx_local * nc, MPI_FLOAT, down, TAG_Y_UP, MPI_COMM_WORLD, &requests[req_idx++]);
    if (down != MPI_PROC_NULL && send_down_count > 0)
        MPI_Isend(send_down, send_down_count, MPI_FLOAT, down, TAG_Y_DOWN, MPI_COMM_WORLD, &requests[req_idx++]);
    if (up != MPI_PROC_NULL)
        MPI_Irecv(recv_up, nz_local * nx_local * nc, MPI_FLOAT, up, TAG_Y_DOWN, MPI_COMM_WORLD, &requests[req_idx++]);

    // Z-direction
    if (front != MPI_PROC_NULL && send_front_count > 0)
        MPI_Isend(send_front, send_front_count, MPI_FLOAT, front, TAG_Z_FRONT, MPI_COMM_WORLD, &requests[req_idx++]);
    if (back != MPI_PROC_NULL)
        MPI_Irecv(recv_back, ny_local * nx_local * nc, MPI_FLOAT, back, TAG_Z_FRONT, MPI_COMM_WORLD, &requests[req_idx++]);
    if (back != MPI_PROC_NULL && send_back_count > 0)
        MPI_Isend(send_back, send_back_count, MPI_FLOAT, back, TAG_Z_BACK, MPI_COMM_WORLD, &requests[req_idx++]);
    if (front != MPI_PROC_NULL)
        MPI_Irecv(recv_front, ny_local * nx_local * nc, MPI_FLOAT, front, TAG_Z_BACK, MPI_COMM_WORLD, &requests[req_idx++]);

    // Wait for all communications to complete before unpacking
    if (req_idx > 0) {
        MPI_Waitall(req_idx, requests, MPI_STATUSES_IGNORE);
    }

    // Unpack halo data with bounds checking
    int idx;
    idx = 0;
    if (left != MPI_PROC_NULL) {
        for (int z = 0; z < nz_local && idx < nz_local * ny_local * nc; z++)
            for (int y = 0; y < ny_local && idx < nz_local * ny_local * nc; y++)
                for (int t = 0; t < nc && idx < nz_local * ny_local * nc; t++)
                    halo_left[z][y][t] = recv_left[idx++];
    }
    idx = 0;
    if (right != MPI_PROC_NULL) {
        for (int z = 0; z < nz_local && idx < nz_local * ny_local * nc; z++)
            for (int y = 0; y < ny_local && idx < nz_local * ny_local * nc; y++)
                for (int t = 0; t < nc && idx < nz_local * ny_local * nc; t++)
                    halo_right[z][y][t] = recv_right[idx++];
    }
    idx = 0;
    if (down != MPI_PROC_NULL) {
        for (int z = 0; z < nz_local && idx < nz_local * nx_local * nc; z++)
            for (int x = 0; x < nx_local && idx < nz_local * nx_local * nc; x++)
                for (int t = 0; t < nc && idx < nz_local * nx_local * nc; t++)
                    halo_down[z][x][t] = recv_down[idx++];
    }
    idx = 0;
    if (up != MPI_PROC_NULL) {
        for (int z = 0; z < nz_local && idx < nz_local * nx_local * nc; z++)
            for (int x = 0; x < nx_local && idx < nz_local * nx_local * nc; x++)
                for (int t = 0; t < nc && idx < nz_local * nx_local * nc; t++)
                    halo_up[z][x][t] = recv_up[idx++];
    }
    idx = 0;
    if (back != MPI_PROC_NULL) {
        for (int y = 0; y < ny_local && idx < ny_local * nx_local * nc; y++)
            for (int x = 0; x < nx_local && idx < ny_local * nx_local * nc; x++)
                for (int t = 0; t < nc && idx < ny_local * nx_local * nc; t++)
                    halo_back[y][x][t] = recv_back[idx++];
    }
    idx = 0;
    if (front != MPI_PROC_NULL) {
        for (int y = 0; y < ny_local && idx < ny_local * nx_local * nc; y++)
            for (int x = 0; x < nx_local && idx < ny_local * nx_local * nc; x++)
                for (int t = 0; t < nc && idx < ny_local * nx_local * nc; t++)
                    halo_front[y][x][t] = recv_front[idx++];
    }

    // Confirm extrema and count
    int *count_min_local = (int *)calloc(nc, sizeof(int));
    int *count_max_local = (int *)calloc(nc, sizeof(int));
    if (!count_min_local || !count_max_local) {
        if (rank == 0) fprintf(stderr, "Rank %d: Failed to allocate count_min_local/count_max_local\n", rank);
        MPI_Finalize();
        return 1;
    }
    confirm_boundary_extrema(local_data, halo_left, halo_right, halo_down, halo_up,
                            halo_back, halo_front, nx_local, ny_local, nz_local, nc,
                            ix, iy, iz, px, py, pz, boundary_min, boundary_min_count,
                            boundary_max, boundary_max_count, is_min_local, is_max_local,
                            count_min_local, count_max_local);

    double t2 = MPI_Wtime();

    // Reduce results
    float *global_min = NULL, *global_max = NULL;
    int *count_min = NULL, *count_max = NULL;
    if (rank == 0) {
        global_min = (float *)malloc(nc * sizeof(float));
        global_max = (float *)malloc(nc * sizeof(float));
        count_min = (int *)malloc(nc * sizeof(int));
        count_max = (int *)malloc(nc * sizeof(int));
        if (!global_min || !global_max || !count_min || !count_max) {
            fprintf(stderr, "Rank 0: Failed to allocate global reduction arrays\n");
            MPI_Finalize();
            return 1;
        }
    }
    MPI_Reduce(local_min, global_min, nc, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_max, global_max, nc, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(count_min_local, count_min, nc, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(count_max_local, count_max, nc, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    // Compute times
    double read_time_local = t1 - t0;
    double main_time_local = t2 - t1;
    double total_time_local = t2 - t0;
    double read_time, main_time, total_time;
    MPI_Reduce(&read_time_local, &read_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&main_time_local, &main_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&total_time_local, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Write output
    if (rank == 0) {
        FILE *out = fopen(output_file, "w");
        if (!out) {
            fprintf(stderr, "Rank 0: Failed to open output file %s\n", output_file);
            MPI_Finalize();
            return 1;
        }
        for (int t = 0; t < nc; t++)
            fprintf(out, "{%d, %d}%s", count_min[t], count_max[t], t < nc-1 ? ", " : "\n");
        for (int t = 0; t < nc; t++)
            fprintf(out, "{%f, %f}%s", global_min[t], global_max[t], t < nc-1 ? ", " : "\n");
        fprintf(out, "%f, %f, %f\n", read_time, main_time, total_time);
        fclose(out);
    }

    // Free memory
    for (int z = 0; z < nz_local; z++) {
        for (int y = 0; y < ny_local; y++) {
            for (int x = 0; x < nx_local; x++) {
                free(local_data[z][y][x]);
                free(is_min_local[z][y][x]);
                free(is_max_local[z][y][x]);
            }
            free(local_data[z][y]);
            free(is_min_local[z][y]);
            free(is_max_local[z][y]);
        }
        free(local_data[z]);
        free(is_min_local[z]);
        free(is_max_local[z]);
    }
    free(local_data);
    free(is_min_local);
    free(is_max_local);
    if (boundary_min) free(boundary_min);
    if (boundary_max) free(boundary_max);

    for (int z = 0; z < nz_local; z++) {
        for (int y = 0; y < ny_local; y++) {
            free(halo_left[z][y]);
            free(halo_right[z][y]);
        }
        free(halo_left[z]);
        free(halo_right[z]);
    }
    free(halo_left);
    free(halo_right);

    for (int z = 0; z < nz_local; z++) {
        for (int x = 0; x < nx_local; x++) {
            free(halo_down[z][x]);
            free(halo_up[z][x]);
        }
        free(halo_down[z]);
        free(halo_up[z]);
    }
    free(halo_down);
    free(halo_up);

    for (int y = 0; y < ny_local; y++) {
        for (int x = 0; x < nx_local; x++) {
            free(halo_back[y][x]);
            free(halo_front[y][x]);
        }
        free(halo_back[y]);
        free(halo_front[y]);
    }
    free(halo_back);
    free(halo_front);

    free(send_right);
    free(recv_left);
    free(send_left);
    free(recv_right);
    free(send_up);
    free(recv_down);
    free(send_down);
    free(recv_up);
    free(send_front);
    free(recv_back);
    free(send_back);
    free(recv_front);

    free(local_min);
    free(local_max);
    free(count_min_local);
    free(count_max_local);
    if (rank == 0) {
        free(global_min);
        free(global_max);
        free(count_min);
        free(count_max);
    }

    MPI_Finalize();
    return 0;
}