/* MPI_File_preallocate on a shared file: wrong data in a later MPI_Bcast, a later
 * MPI_File_set_size failing, and the file size doubling.
 *
 *   mpicc -o prealloc_bug prealloc_bug.c
 *   mpiexec -n 4 ./prealloc_bug /tmp
 *
 * Every rank makes the same calls with the same arguments. Ranks other than 0 enter
 * MPI_File_preallocate one second after rank 0, which MPI permits (collective calls
 * need not start at the same time). Each part uses its own communicator and file. */
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>

static void report(int rank, const char *what, int rc)
{
    char msg[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(rc, msg, &len);
    printf("rank %d: %s returned %d (%s)\n", rank, what, rc, msg);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "/tmp";
    char name[2][1024], version[MPI_MAX_LIBRARY_VERSION_STRING];
    int rank, rc, value, len;
    MPI_Comm comm[2];
    MPI_File fh;
    MPI_Offset size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        MPI_Get_library_version(version, &len);
        printf("%.*s\n", len, version);
    }
    for (int i = 0; i < 2; i++) {
        snprintf(name[i], sizeof name[i], "%s/prealloc_bug_%d", dir, i + 1);
        MPI_Comm_dup(MPI_COMM_WORLD, &comm[i]);
    }

    /* Part 1: preallocate to the size the file already has. Expected: the size stays 200
     * and the MPI_Bcast delivers 4242 on every rank. */
    MPI_File_open(comm[0], name[0], MPI_MODE_CREATE | MPI_MODE_RDWR | MPI_MODE_DELETE_ON_CLOSE,
                  MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 200);
    MPI_Barrier(comm[0]);
    if (rank != 0) sleep(1);
    rc = MPI_File_preallocate(fh, 200);
    report(rank, "part 1: MPI_File_preallocate(fh, 200) on a 200-byte file", rc);
    MPI_File_get_size(fh, &size);
    printf("rank %d: part 1: size after MPI_File_preallocate: %lld (expected 200)\n", rank,
           (long long)size);
    value = rank == 0 ? 4242 : -1;
    MPI_Bcast(&value, 1, MPI_INT, 0, comm[0]);
    printf("rank %d: part 1: MPI_Bcast from rank 0 delivered %d (expected 4242)\n", rank, value);
    fflush(stdout);
    MPI_File_close(&fh);

    /* Part 2: preallocate that grows the file, then shrink it. Expected: every call returns
     * MPI_SUCCESS on every rank. */
    MPI_File_open(comm[1], name[1], MPI_MODE_CREATE | MPI_MODE_RDWR | MPI_MODE_DELETE_ON_CLOSE,
                  MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 100);
    MPI_Barrier(comm[1]);
    if (rank != 0) sleep(1);
    rc = MPI_File_preallocate(fh, 200);
    report(rank, "part 2: MPI_File_preallocate(fh, 200) on a 100-byte file", rc);
    MPI_Barrier(comm[1]);
    rc = MPI_File_set_size(fh, 64);
    report(rank, "part 2: MPI_File_set_size(fh, 64)", rc);
    if (rc != MPI_SUCCESS) {
        /* Rank 0 now waits in MPI_File_set_size for this rank; end the run. */
        sleep(1);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_File_close(&fh);
    MPI_Finalize();
    return 0;
}
