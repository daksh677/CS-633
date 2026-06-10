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

// Function to check if a point is a local minimum
int is_local_min(float ****data, float ***halo_left, float ***halo_right,
                 float ***halo_down, float ***halo_up, float ***halo_back,
                 float ***halo_front, int x, int y, int z, int t, int nx_local,
                 int ny_local, int nz_local, int ix, int iy, int iz, int px,
                 int py, int pz) {
    float val = data[z][y][x][t];
    // Left neighbor
    if ((x > 0 && val >= data[z][y][x-1][t]) ||
        (x == 0 && ix > 0 && val >= halo_left[z][y][t]))
        return 0;
    // Right neighbor
    if ((x < nx_local-1 && val >= data[z][y][x+1][t]) ||
        (x == nx_local-1 && ix < px-1 && val >= halo_right[z][y][t]))
        return 0;
    // Down neighbor
    if ((y > 0 && val >= data[z][y-1][x][t]) ||
        (y == 0 && iy > 0 && val >= halo_down[z][x][t]))
        return 0;
    // Up neighbor
    if ((y < ny_local-1 && val >= data[z][y+1][x][t]) ||
        (y == ny_local-1 && iy < py-1 && val >= halo_up[z][x][t]))
        return 0;
    // Back neighbor
    if ((z > 0 && val >= data[z-1][y][x][t]) ||
        (z == 0 && iz > 0 && val >= halo_back[y][x][t]))
        return 0;
    // Front neighbor
    if ((z < nz_local-1 && val >= data[z+1][y][x][t]) ||
        (z == nz_local-1 && iz < pz-1 && val >= halo_front[y][x][t]))
        return 0;
    return 1;
}

// Function to check if a point is a local maximum
int is_local_max(float ****data, float ***halo_left, float ***halo_right,
                 float ***halo_down, float ***halo_up, float ***halo_back,
                 float ***halo_front, int x, int y, int z, int t, int nx_local,
                 int ny_local, int nz_local, int ix, int iy, int iz, int px,
                 int py, int pz) {
    float val = data[z][y][x][t];
    // Left neighbor
    if ((x > 0 && val <= data[z][y][x-1][t]) ||
        (x == 0 && ix > 0 && val <= halo_left[z][y][t]))
        return 0;
    // Right neighbor
    if ((x < nx_local-1 && val <= data[z][y][x+1][t]) ||
        (x == nx_local-1 && ix < px-1 && val <= halo_right[z][y][t]))
        return 0;
    // Down neighbor
    if ((y > 0 && val <= data[z][y-1][x][t]) ||
        (y == 0 && iy > 0 && val <= halo_down[z][x][t]))
        return 0;
    // Up neighbor
    if ((y < ny_local-1 && val <= data[z][y+1][x][t]) ||
        (y == ny_local-1 && iy < py-1 && val <= halo_up[z][x][t]))
        return 0;
    // Back neighbor
    if ((z > 0 && val <= data[z-1][y][x][t]) ||
        (z == 0 && iz > 0 && val <= halo_back[y][x][t]))
        return 0;
    // Front neighbor
    if ((z < nz_local-1 && val <= data[z+1][y][x][t]) ||
        (z == nz_local-1 && iz < pz-1 && val <= halo_front[y][x][t]))
        return 0;
    return 1;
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

    // Compute process coordinates
    int iz = rank / (px * py);
    int iy = (rank / px) % py;
    int ix = rank % px;

    // Compute local grid sizes (assuming divisibility)
    int nx_local = nx / px;
    int ny_local = ny / py;
    int nz_local = nz / pz;

    // Compute global start indices
    int x_start = ix * nx_local;
    int y_start = iy * ny_local;
    int z_start = iz * nz_local;

    // Allocate local data
    float ****local_data = (float ****)malloc(nz_local * sizeof(float ***));
    for (int z = 0; z < nz_local; z++) {
        local_data[z] = (float ***)malloc(ny_local * sizeof(float **));
        for (int y = 0; y < ny_local; y++) {
            local_data[z][y] = (float **)malloc(nx_local * sizeof(float *));
            for (int x = 0; x < nx_local; x++) {
                local_data[z][y][x] = (float *)malloc(nc * sizeof(float));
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
                fseek(fp, offset, SEEK_SET);
                fread(local_data[z][y][x], sizeof(float), nc, fp);
            }
        }
    }
    fclose(fp);
    double t1 = MPI_Wtime();

    // Compute local min/max per time step
    float *local_min = (float *)malloc(nc * sizeof(float));
    float *local_max = (float *)malloc(nc * sizeof(float));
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

    // Allocate halo arrays
    float ***halo_left = (float ***)malloc(nz_local * sizeof(float **));
    float ***halo_right = (float ***)malloc(nz_local * sizeof(float **));
    for (int z = 0; z < nz_local; z++) {
        halo_left[z] = (float **)malloc(ny_local * sizeof(float *));
        halo_right[z] = (float **)malloc(ny_local * sizeof(float *));
        for (int y = 0; y < ny_local; y++) {
            halo_left[z][y] = (float *)malloc(nc * sizeof(float));
            halo_right[z][y] = (float *)malloc(nc * sizeof(float));
        }
    }
    float ***halo_down = (float ***)malloc(nz_local * sizeof(float **));
    float ***halo_up = (float ***)malloc(nz_local * sizeof(float **));
    for (int z = 0; z < nz_local; z++) {
        halo_down[z] = (float **)malloc(nx_local * sizeof(float *));
        halo_up[z] = (float **)malloc(nx_local * sizeof(float *));
        for (int x = 0; x < nx_local; x++) {
            halo_down[z][x] = (float *)malloc(nc * sizeof(float));
            halo_up[z][x] = (float *)malloc(nc * sizeof(float));
        }
    }
    float ***halo_back = (float ***)malloc(ny_local * sizeof(float **));
    float ***halo_front = (float ***)malloc(ny_local * sizeof(float **));
    for (int y = 0; y < ny_local; y++) {
        halo_back[y] = (float **)malloc(nx_local * sizeof(float *));
        halo_front[y] = (float **)malloc(nx_local * sizeof(float *));
        for (int x = 0; x < nx_local; x++) {
            halo_back[y][x] = (float *)malloc(nc * sizeof(float));
            halo_front[y][x] = (float *)malloc(nc * sizeof(float));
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

    // Neighbor ranks
    int left = (ix > 0) ? rank - 1 : MPI_PROC_NULL;
    int right = (ix < px-1) ? rank + 1 : MPI_PROC_NULL;
    int down = (iy > 0) ? rank - px : MPI_PROC_NULL;
    int up = (iy < py-1) ? rank + px : MPI_PROC_NULL;
    int back = (iz > 0) ? rank - px * py : MPI_PROC_NULL;
    int front = (iz < pz-1) ? rank + px * py : MPI_PROC_NULL;

    // Halo exchange for X-direction
    int idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int y = 0; y < ny_local; y++)
            for (int t = 0; t < nc; t++)
                send_right[idx++] = local_data[z][y][nx_local-1][t];
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int y = 0; y < ny_local; y++)
            for (int t = 0; t < nc; t++)
                send_left[idx++] = local_data[z][y][0][t];
    if (right != MPI_PROC_NULL)
        MPI_Send(send_right, nz_local * ny_local * nc, MPI_FLOAT, right, TAG_X_RIGHT, MPI_COMM_WORLD);
    if (left != MPI_PROC_NULL)
        MPI_Recv(recv_left, nz_local * ny_local * nc, MPI_FLOAT, left, TAG_X_RIGHT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (left != MPI_PROC_NULL)
        MPI_Send(send_left, nz_local * ny_local * nc, MPI_FLOAT, left, TAG_X_LEFT, MPI_COMM_WORLD);
    if (right != MPI_PROC_NULL)
        MPI_Recv(recv_right, nz_local * ny_local * nc, MPI_FLOAT, right, TAG_X_LEFT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int y = 0; y < ny_local; y++)
            for (int t = 0; t < nc; t++)
                halo_left[z][y][t] = recv_left[idx++];
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int y = 0; y < ny_local; y++)
            for (int t = 0; t < nc; t++)
                halo_right[z][y][t] = recv_right[idx++];

    // Halo exchange for Y-direction
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                send_up[idx++] = local_data[z][ny_local-1][x][t];
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                send_down[idx++] = local_data[z][0][x][t];
    if (up != MPI_PROC_NULL)
        MPI_Send(send_up, nz_local * nx_local * nc, MPI_FLOAT, up, TAG_Y_UP, MPI_COMM_WORLD);
    if (down != MPI_PROC_NULL)
        MPI_Recv(recv_down, nz_local * nx_local * nc, MPI_FLOAT, down, TAG_Y_UP, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (down != MPI_PROC_NULL)
        MPI_Send(send_down, nz_local * nx_local * nc, MPI_FLOAT, down, TAG_Y_DOWN, MPI_COMM_WORLD);
    if (up != MPI_PROC_NULL)
        MPI_Recv(recv_up, nz_local * nx_local * nc, MPI_FLOAT, up, TAG_Y_DOWN, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                halo_down[z][x][t] = recv_down[idx++];
    idx = 0;
    for (int z = 0; z < nz_local; z++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                halo_up[z][x][t] = recv_up[idx++];

    // Halo exchange for Z-direction
    idx = 0;
    for (int y = 0; y < ny_local; y++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                send_front[idx++] = local_data[nz_local-1][y][x][t];
    idx = 0;
    for (int y = 0; y < ny_local; y++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                send_back[idx++] = local_data[0][y][x][t];
    if (front != MPI_PROC_NULL)
        MPI_Send(send_front, ny_local * nx_local * nc, MPI_FLOAT, front, TAG_Z_FRONT, MPI_COMM_WORLD);
    if (back != MPI_PROC_NULL)
        MPI_Recv(recv_back, ny_local * nx_local * nc, MPI_FLOAT, back, TAG_Z_FRONT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (back != MPI_PROC_NULL)
        MPI_Send(send_back, ny_local * nx_local * nc, MPI_FLOAT, back, TAG_Z_BACK, MPI_COMM_WORLD);
    if (front != MPI_PROC_NULL)
        MPI_Recv(recv_front, ny_local * nx_local * nc, MPI_FLOAT, front, TAG_Z_BACK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    idx = 0;
    for (int y = 0; y < ny_local; y++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                halo_back[y][x][t] = recv_back[idx++];
    idx = 0;
    for (int y = 0; y < ny_local; y++)
        for (int x = 0; x < nx_local; x++)
            for (int t = 0; t < nc; t++)
                halo_front[y][x][t] = recv_front[idx++];

    // Compute local counts
    int *count_min_local = (int *)calloc(nc, sizeof(int));
    int *count_max_local = (int *)calloc(nc, sizeof(int));
    for (int t = 0; t < nc; t++)
        for (int z = 0; z < nz_local; z++)
            for (int y = 0; y < ny_local; y++)
                for (int x = 0; x < nx_local; x++) {
                    count_min_local[t] += is_local_min(local_data, halo_left, halo_right,
                        halo_down, halo_up, halo_back, halo_front, x, y, z, t,
                        nx_local, ny_local, nz_local, ix, iy, iz, px, py, pz);
                    count_max_local[t] += is_local_max(local_data, halo_left, halo_right,
                        halo_down, halo_up, halo_back, halo_front, x, y, z, t,
                        nx_local, ny_local, nz_local, ix, iy, iz, px, py, pz);
                }

    double t2 = MPI_Wtime();

    // Reduce results
    float *global_min = NULL, *global_max = NULL;
    int *count_min = NULL, *count_max = NULL;
    if (rank == 0) {
        global_min = (float *)malloc(nc * sizeof(float));
        global_max = (float *)malloc(nc * sizeof(float));
        count_min = (int *)malloc(nc * sizeof(int));
        count_max = (int *)malloc(nc * sizeof(int));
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
            for (int x = 0; x < nx_local; x++)
                free(local_data[z][y][x]);
            free(local_data[z][y]);
        }
        free(local_data[z]);
    }
    free(local_data);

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
