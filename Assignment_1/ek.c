#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

int LIDX(int x, int y, int z, int lNX, int lNY)
{
  return (z * lNY + y) * lNX + x;
}

int EXTIDX(int x, int y, int z, int lNX, int lNY)
{
  return (z * (lNY + 2) + y) * (lNX + 2) + x;
}

int isLocalMin(const float *extData, int x, int y, int z, int lNX, int lNY, int lNZ, int sx, int sy, int sz, int NX, int NY, int NZ)
{
  int dx[6] = {-1, 1, 0, 0, 0, 0};
  int dy[6] = {0, 0, -1, 1, 0, 0};
  int dz[6] = {0, 0, 0, 0, -1, 1};
  float center = extData[EXTIDX(x, y, z, lNX, lNY)];
  for (int i = 0; i < 6; i++)
  {
    int nx = x + dx[i], ny = y + dy[i], nz = z + dz[i];
    int gx = sx + (nx - 1), gy = sy + (ny - 1), gz = sz + (nz - 1);
    if (gx < 0 || gx >= NX || gy < 0 || gy >= NY || gz < 0 || gz >= NZ)
      continue;
    float neighbor = extData[EXTIDX(nx, ny, nz, lNX, lNY)];
    if (center >= neighbor)
      return 0;
  }
  return 1;
}

int isLocalMax(const float *extData, int x, int y, int z, int lNX, int lNY, int lNZ, int sx, int sy, int sz, int NX, int NY, int NZ)
{
  int dx[6] = {-1, 1, 0, 0, 0, 0};
  int dy[6] = {0, 0, -1, 1, 0, 0};
  int dz[6] = {0, 0, 0, 0, -1, 1};
  float center = extData[EXTIDX(x, y, z, lNX, lNY)];
  for (int i = 0; i < 6; i++)
  {
    int nx = x + dx[i], ny = y + dy[i], nz = z + dz[i];
    int gx = sx + (nx - 1), gy = sy + (ny - 1), gz = sz + (nz - 1);
    if (gx < 0 || gx >= NX || gy < 0 || gy >= NY || gz < 0 || gz >= NZ)
      continue;
    float neighbor = extData[EXTIDX(nx, ny, nz, lNX, lNY)];
    if (center <= neighbor)
      return 0;
  }
  return 1;
}

int main(int argc, char *argv[])
{
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  if (argc != 10)
  {
    if (rank == 0)
      fprintf(stderr, "Usage: %s datafile PX PY PZ NX NY NZ NC outputfile\n", argv[0]);
    MPI_Finalize();
    return 1;
  }

  char *df = argv[1];
  int PX = atoi(argv[2]), PY = atoi(argv[3]), PZ = atoi(argv[4]);
  int NX = atoi(argv[5]), NY = atoi(argv[6]), NZ = atoi(argv[7]);
  int NC = atoi(argv[8]);
  char *outFile = argv[9];
  double loc_read_time = 0.0;
  double loc_main_time = 0.0;
  double loc_total_time = 0.0;
  if (PX * PY * PZ != size)
  {
    if (rank == 0)
      fprintf(stderr, "Error: PX*PY*PZ != # of processes\n");
    MPI_Finalize();
    return 1;
  }

  double t_init = MPI_Wtime();

  int tot = NX * NY * NZ;
  float *allData = NULL;
  // we want to use collective i/o to read
  // which process reads what?

  if (rank == 0)
  {
    allData = (float *)malloc(tot * NC * sizeof(float));
    FILE *fp = fopen(df, "rb");
    if (!fp)
    {
      fprintf(stderr, "Cannot open file %s\n", df);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    size_t read = fread(allData, sizeof(float), tot * NC, fp);
    if (read != (size_t)tot * NC)
    {
      fprintf(stderr, "Error reading binary file %s\n", df);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fclose(fp);
  }

  double t_file = MPI_Wtime();

  int lNX = NX / PX, lNY = NY / PY, lNZ = NZ / PZ;
  int subCount = lNX * lNY * lNZ;
  int zProc = rank / (PX * PY);
  int rem = rank % (PX * PY);
  int yProc = rem / PX, xProc = rem % PX;
  int sx = xProc * lNX, sy = yProc * lNY, sz = zProc * lNZ;

  long long *minimaCounts = (long long *)calloc(NC, sizeof(long long));
  long long *maximaCounts = (long long *)calloc(NC, sizeof(long long));
  float *globalMins = (float *)malloc(NC * sizeof(float));
  float *globalMaxs = (float *)malloc(NC * sizeof(float));

  float *localData = (float *)malloc(subCount * sizeof(float));
  float *extData = (float *)malloc((lNX + 2) * (lNY + 2) * (lNZ + 2) * sizeof(float));
  float *bufferYZ = (float *)malloc(lNY * lNZ * sizeof(float));
  float *recvBufferYZ = (float *)malloc(lNY * lNZ * sizeof(float));
  float *bufferXZ = (float *)malloc(lNX * lNZ * sizeof(float));
  float *recvBufferXZ = (float *)malloc(lNX * lNZ * sizeof(float));
  float *bufferXY = (float *)malloc(lNX * lNY * sizeof(float));
  float *recvBufferXY = (float *)malloc(lNX * lNY * sizeof(float));

  double t_main_start = MPI_Wtime();
  loc_read_time += t_main_start - t_init;
  for (int t = 0; t < NC; t++)
  {
    // Distribute data
    double t1 = MPI_Wtime();
    if (rank == 0)
    {
      for (int rr = 0; rr < size; rr++)
      {
        int rz = rr / (PX * PY), rrem = rr % (PX * PY);
        int ry = rrem / PX, rx = rrem % PX;
        int sx_local = rx * lNX, sy_local = ry * lNY, sz_local = rz * lNZ;
        float *buf = (rr == 0) ? localData : (float *)malloc(subCount * sizeof(float));
        int idx = 0;
        for (int z = sz_local; z < sz_local + lNZ; z++)
        {
          for (int y = sy_local; y < sy_local + lNY; y++)
          {
            for (int x = sx_local; x < sx_local + lNX; x++)
            {
              int globalIdx = (z * NY + y) * NX + x;
              buf[idx++] = allData[globalIdx * NC + t];
            }
          }
        }
        if (rr != 0)
        {
          MPI_Send(buf, subCount, MPI_FLOAT, rr, t, MPI_COMM_WORLD);
          free(buf);
        }
      }
    }
    else
    {
      MPI_Recv(localData, subCount, MPI_FLOAT, 0, t, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // Fill extData
    memset(extData, 0, (lNX + 2) * (lNY + 2) * (lNZ + 2) * sizeof(float));
    for (int z = 0; z < lNZ; z++)
    {
      for (int y = 0; y < lNY; y++)
      {
        for (int x = 0; x < lNX; x++)
        {
          int srcIdx = LIDX(x, y, z, lNX, lNY);
          extData[EXTIDX(x + 1, y + 1, z + 1, lNX, lNY)] = localData[srcIdx];
        }
      }
    }
    double t2 = MPI_Wtime();
    // Halo exchanges with Sendrecv
    if (xProc < PX - 1)
    {
      int idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int y = 1; y <= lNY; y++)
          bufferYZ[idx++] = extData[EXTIDX(lNX, y, z, lNX, lNY)];
      int nbrRank = zProc * (PX * PY) + yProc * PX + (xProc + 1);
      MPI_Sendrecv(bufferYZ, lNY * lNZ, MPI_FLOAT, nbrRank, t,
                   recvBufferYZ, lNY * lNZ, MPI_FLOAT, nbrRank, t,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int y = 1; y <= lNY; y++)
          extData[EXTIDX(lNX + 1, y, z, lNX, lNY)] = recvBufferYZ[idx++];
    }
    if (xProc > 0)
    {
      int idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int y = 1; y <= lNY; y++)
          bufferYZ[idx++] = extData[EXTIDX(1, y, z, lNX, lNY)];
      int nbrRank = zProc * (PX * PY) + yProc * PX + (xProc - 1);
      MPI_Sendrecv(bufferYZ, lNY * lNZ, MPI_FLOAT, nbrRank, t,
                   recvBufferYZ, lNY * lNZ, MPI_FLOAT, nbrRank, t,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int y = 1; y <= lNY; y++)
          extData[EXTIDX(0, y, z, lNX, lNY)] = recvBufferYZ[idx++];
    }
    if (yProc < PY - 1)
    {
      int idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int x = 1; x <= lNX; x++)
          bufferXZ[idx++] = extData[EXTIDX(x, lNY, z, lNX, lNY)];
      int nbrRank = zProc * (PX * PY) + (yProc + 1) * PX + xProc;
      MPI_Sendrecv(bufferXZ, lNX * lNZ, MPI_FLOAT, nbrRank, t + NC,
                   recvBufferXZ, lNX * lNZ, MPI_FLOAT, nbrRank, t + NC,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int x = 1; x <= lNX; x++)
          extData[EXTIDX(x, lNY + 1, z, lNX, lNY)] = recvBufferXZ[idx++];
    }
    if (yProc > 0)
    {
      int idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int x = 1; x <= lNX; x++)
          bufferXZ[idx++] = extData[EXTIDX(x, 1, z, lNX, lNY)];
      int nbrRank = zProc * (PX * PY) + (yProc - 1) * PX + xProc;
      MPI_Sendrecv(bufferXZ, lNX * lNZ, MPI_FLOAT, nbrRank, t + NC,
                   recvBufferXZ, lNX * lNZ, MPI_FLOAT, nbrRank, t + NC,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      idx = 0;
      for (int z = 1; z <= lNZ; z++)
        for (int x = 1; x <= lNX; x++)
          extData[EXTIDX(x, 0, z, lNX, lNY)] = recvBufferXZ[idx++];
    }
    if (zProc < PZ - 1)
    {
      int idx = 0;
      for (int y = 1; y <= lNY; y++)
        for (int x = 1; x <= lNX; x++)
          bufferXY[idx++] = extData[EXTIDX(x, y, lNZ, lNX, lNY)];
      int nbrRank = (zProc + 1) * (PX * PY) + yProc * PX + xProc;
      MPI_Sendrecv(bufferXY, lNX * lNY, MPI_FLOAT, nbrRank, t + 2 * NC,
                   recvBufferXY, lNX * lNY, MPI_FLOAT, nbrRank, t + 2 * NC,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      idx = 0;
      for (int y = 1; y <= lNY; y++)
        for (int x = 1; x <= lNX; x++)
          extData[EXTIDX(x, y, lNZ + 1, lNX, lNY)] = recvBufferXY[idx++];
    }
    if (zProc > 0)
    {
      int idx = 0;
      for (int y = 1; y <= lNY; y++)
        for (int x = 1; x <= lNX; x++)
          bufferXY[idx++] = extData[EXTIDX(x, y, 1, lNX, lNY)];
      int nbrRank = (zProc - 1) * (PX * PY) + yProc * PX + xProc;
      MPI_Sendrecv(bufferXY, lNX * lNY, MPI_FLOAT, nbrRank, t + 2 * NC,
                   recvBufferXY, lNX * lNY, MPI_FLOAT, nbrRank, t + 2 * NC,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      idx = 0;
      for (int y = 1; y <= lNY; y++)
        for (int x = 1; x <= lNX; x++)
          extData[EXTIDX(x, y, 0, lNX, lNY)] = recvBufferXY[idx++];
    }

    // Compute statistics
    float localMaxVal = -FLT_MAX, localMinVal = FLT_MAX;
    long long localMinimaCount = 0, localMaximaCount = 0;
    for (int z = 1; z <= lNZ; z++)
    {
      for (int y = 1; y <= lNY; y++)
      {
        for (int x = 1; x <= lNX; x++)
        {
          float val = extData[EXTIDX(x, y, z, lNX, lNY)];
          if (val > localMaxVal)
            localMaxVal = val;
          if (val < localMinVal)
            localMinVal = val;
          if (isLocalMin(extData, x, y, z, lNX, lNY, lNZ, sx, sy, sz, NX, NY, NZ))
            localMinimaCount++;
          if (isLocalMax(extData, x, y, z, lNX, lNY, lNZ, sx, sy, sz, NX, NY, NZ))
            localMaximaCount++;
        }
      }
    }

    // Reduce results
    float globalMaxVal, globalMinVal;
    long long globalMinimaCount, globalMaximaCount;
    MPI_Reduce(&localMaxVal, &globalMaxVal, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMinVal, &globalMinVal, 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMinimaCount, &globalMinimaCount, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMaximaCount, &globalMaximaCount, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
      minimaCounts[t] = globalMinimaCount;
      maximaCounts[t] = globalMaximaCount;
      globalMins[t] = globalMinVal;
      globalMaxs[t] = globalMaxVal;
    }
    double t3 = MPI_Wtime();
    loc_read_time += t2 - t1;
    loc_main_time += t3 - t2;
  }

  double t_main_end = MPI_Wtime();
  loc_total_time = t_main_end - t_init;
  double read_time, main_time, total_time;
  MPI_Reduce(&loc_read_time, &read_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&loc_main_time, &main_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&loc_total_time, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  if (rank == 0)
  {
    FILE *fpOut = fopen(outFile, "w");
    if (!fpOut)
    {
      fprintf(stderr, "Cannot open output file %s\n", outFile);
    }
    else
    {
      for (int t = 0; t < NC; t++)
      {
        fprintf(fpOut, "(%lld, %lld)%s", minimaCounts[t], maximaCounts[t], t < NC - 1 ? " " : "\n");
      }
      for (int t = 0; t < NC; t++)
      {
        fprintf(fpOut, "(%f, %f)%s", globalMins[t], globalMaxs[t], t < NC - 1 ? " " : "\n");
      }
      fprintf(fpOut, "%lf %lf %lf\n", read_time, main_time, total_time);
      fclose(fpOut);
    }
    free(allData);
  }

  free(localData);
  free(extData);
  free(bufferYZ);
  free(recvBufferYZ);
  free(bufferXZ);
  free(recvBufferXZ);
  free(bufferXY);
  free(recvBufferXY);
  free(minimaCounts);
  free(maximaCounts);
  free(globalMins);
  free(globalMaxs);

  MPI_Finalize();
  return 0;
}

