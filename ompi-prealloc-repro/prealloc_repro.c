/*
 * MPI_File_preallocate followed by MPI_File_set_size on a shared file.
 *
 * Every call below is collective over the file's communicator, every rank passes the same
 * arguments, and nothing requires the ranks to enter a collective at the same time (a rank
 * that sleeps before a collective call is a correct MPI program). So every call must return
 * MPI_SUCCESS on every rank.
 *
 * Usage: prealloc_repro <mode> [arg]
 *   delay  R   rank R sleeps DELAY_MS before MPI_File_preallocate (R = -1: every rank but 0).
 *              One iteration. A failing rank prints its line and calls MPI_Abort(…, 2).
 *   retry  R   as delay, but a rank whose MPI_File_set_size(64) fails calls it once more and
 *              the run continues to close and finalize. Exit 0 when every retry succeeded.
 *   nogrow R   as delay, but the file is grown to 200 with MPI_File_set_size first, so
 *              MPI_File_preallocate(200) does not grow it (negative control).
 *   self   R   as delay, but each rank opens its own file on MPI_COMM_SELF (no shared file).
 *   userbcast R  as nogrow, then rank 0 broadcasts 4242 with MPI_Bcast on MPI_COMM_WORLD (the
 *              communicator the file was opened on) and every rank prints what it received.
 *   race   N   no sleep, N iterations; the first failure is reported and aborts the run.
 *   setsize R S  as delay, but the follow-up call is MPI_File_set_size(S) instead of (64); it
 *              prints "SETSIZE" with the return code on every rank that gets past the call.
 *   racebcast N  as race (the file grows from 100 to 200 in each iteration), plus an MPI_Bcast
 *              of the iteration number from rank 0 on MPI_COMM_WORLD after MPI_File_preallocate;
 *              a rank that receives another value prints "RACEBCAST" and aborts the run.
 *
 * Output: one "RESULT" line per rank at the end, or one "FAIL" line per failing rank.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DELAY_MS 500

static int rank;

static void die(const char *what, int rc, int code)
{
    char msg[MPI_MAX_ERROR_STRING];
    int len = 0, cls = -1;
    MPI_Error_class(rc, &cls);
    MPI_Error_string(rc, msg, &len);
    printf("FAIL rank %d: %s returned %d (class %d: %s)\n", rank, what, rc, cls, msg);
    fflush(stdout);
    sleep(1); /* let the other failing ranks print too */
    MPI_Abort(MPI_COMM_WORLD, code);
}

static void check(int rc, const char *what)
{
    if (rc != MPI_SUCCESS) {
        die(what, rc, 4);
    }
}

int main(int argc, char **argv)
{
    int size, iters = 1, delay_rank = -1, retried = 0, retry_ok = 1;
    const char *mode = argc > 1 ? argv[1] : "delay";
    char name[512];
    MPI_File fh;
    MPI_Offset got;
    MPI_Comm fcomm = MPI_COMM_WORLD;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Offset target = 64;
    if (strcmp(mode, "race") == 0 || strcmp(mode, "racebcast") == 0) {
        iters = argc > 2 ? atoi(argv[2]) : 100;
    } else if (strcmp(mode, "delay") == 0 || strcmp(mode, "retry") == 0 ||
               strcmp(mode, "nogrow") == 0 || strcmp(mode, "self") == 0 ||
               strcmp(mode, "userbcast") == 0 || strcmp(mode, "setsize") == 0) {
        delay_rank = argc > 2 ? atoi(argv[2]) : -1;
        if (strcmp(mode, "setsize") == 0 && argc > 3) {
            target = strtoll(argv[3], NULL, 0);
        }
    } else {
        if (rank == 0) {
            fprintf(stderr, "unknown mode %s\n", mode);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int sleeps = strncmp(mode, "race", 4) != 0 && rank != 0 && (delay_rank < 0 || delay_rank == rank);

    if (rank == 0) {
        const char *dir = getenv("TMPDIR");
        snprintf(name, sizeof name, "%s/prealloc-repro-%ld-n%d", dir ? dir : "/tmp",
                 (long)getpid(), size);
    }
    MPI_Bcast(name, sizeof name, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (strcmp(mode, "self") == 0) {
        size_t len = strlen(name);
        snprintf(name + len, sizeof name - len, ".r%d", rank);
        fcomm = MPI_COMM_SELF;
    }

    check(MPI_File_open(fcomm, name, MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh),
          "MPI_File_open");
    /* Files default to MPI_ERRORS_RETURN; set it anyway so the program says what it relies on. */
    check(MPI_File_set_errhandler(fh, MPI_ERRORS_RETURN), "MPI_File_set_errhandler");

    for (int it = 0; it < iters; it++) {
        int first = (strcmp(mode, "nogrow") == 0 || strcmp(mode, "userbcast") == 0) ? 200 : 100;
        check(MPI_File_set_size(fh, first), "MPI_File_set_size (first)");
        MPI_Barrier(MPI_COMM_WORLD);
        if (sleeps) {
            usleep(DELAY_MS * 1000);
        }
        check(MPI_File_preallocate(fh, 200), "MPI_File_preallocate(200)");
        check(MPI_File_get_size(fh, &got), "MPI_File_get_size");
        if (got != 200) {
            printf("NOTE rank %d iter %d: get_size after preallocate = %lld\n", rank, it,
                   (long long)got);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (strcmp(mode, "userbcast") == 0) {
            int v = rank == 0 ? 4242 : -1;
            MPI_Bcast(&v, 1, MPI_INT, 0, MPI_COMM_WORLD);
            printf("USERBCAST rank %d: MPI_Bcast of 4242 from rank 0 delivered %d\n", rank, v);
            fflush(stdout);
        }
        if (strcmp(mode, "racebcast") == 0) {
            int v = rank == 0 ? 1000 + it : -1;
            MPI_Bcast(&v, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (v != 1000 + it) {
                printf("RACEBCAST rank %d iter %d: MPI_Bcast of %d from rank 0 delivered %d\n",
                       rank, it, 1000 + it, v);
                fflush(stdout);
                sleep(1);
                MPI_Abort(MPI_COMM_WORLD, 5);
            }
        }

        int rc = MPI_File_set_size(fh, target);
        if (strcmp(mode, "setsize") == 0) {
            printf("SETSIZE rank %d: MPI_File_set_size(%lld) returned %d\n", rank,
                   (long long)target, rc);
            fflush(stdout);
        }
        if (rc != MPI_SUCCESS) {
            if (strcmp(mode, "retry") == 0) {
                int cls = -1;
                MPI_Error_class(rc, &cls);
                int rc2 = MPI_File_set_size(fh, 64);
                printf("RETRY rank %d: MPI_File_set_size(64) returned %d (class %d), "
                       "the same call again returned %d\n",
                       rank, rc, cls, rc2);
                fflush(stdout);
                retried = 1;
                retry_ok = retry_ok && rc2 == MPI_SUCCESS;
            } else {
                char what[96];
                snprintf(what, sizeof what, "iteration %d: MPI_File_set_size(64)", it);
                die(what, rc, 2);
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        check(MPI_File_get_size(fh, &got), "MPI_File_get_size");
        if (got != target) {
            printf("NOTE rank %d iter %d: get_size after set_size(target) = %lld\n", rank, it,
                   (long long)got);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    check(MPI_File_close(&fh), "MPI_File_close");
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0 || fcomm == MPI_COMM_SELF) {
        MPI_File_delete(name, MPI_INFO_NULL);
    }
    printf("RESULT rank %d/%d mode %s: %d iteration(s) done, sleeps=%d, retried=%d, "
           "retry_ok=%d\n",
           rank, size, mode, iters, sleeps, retried, retry_ok);
    MPI_Finalize();
    return retry_ok ? 0 : 3;
}
