/* Throwaway reproducer: the `status_arrays` scenario of tests/native_collectives.rs (fork
 * branches arr-s3b / native-status-arrays) in plain C, no rsmpi-rt code involved.
 *
 * Same process shape as the Rust scenario binary: MPI_Init_thread(FUNNELED), a host duplicate
 * of MPI_COMM_WORLD, a barrier, steps 1 to 7 of `status_arrays` on the host duplicate (step 6 on
 * a duplicate of the host duplicate), a barrier, MPI_Comm_free of the host duplicate,
 * MPI_Finalize. Same tags, counts, payloads, posting order and completion calls.
 *
 * Not checked here: that MPI_ERROR stays pre-set under rc == 0. That is a property of the rsmpi-rt
 * wrapper (it copies MPI_ERROR back only under MPI_ERR_IN_STATUS, MPI-4.1 3.2.5); Open MPI's own
 * MPI_Waitall writes the field in every case, so the check cannot hold in plain C.
 *
 * argv[1] selects step 6:
 *   plain  MPI_Waitall([fits, truncated])                       (state of 12b8c34e)
 *   gs     MPI_Request_get_status poll on both, then Waitall    (state of 9a4d6309 / 5f8bdc63)
 *   bar    Waitall, then a barrier on the host comm before the sends' waits (8c2fb455)
 *   ta     MPI_Testall polling loop instead of Waitall          (state of 2273c879 / 14f0a165)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int rank, size, prev, next;
static MPI_Comm host;

#define P(...) do { printf("rank %d: ", rank); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
#define CHECK(rc, what) do { if ((rc) != MPI_SUCCESS) { P("FAIL %s rc %d", what, rc); MPI_Abort(MPI_COMM_WORLD, 2); } } while (0)
#define ASSERT(c, ...) do { if (!(c)) { printf("rank %d: ASSERT FAILED: ", rank); printf(__VA_ARGS__); printf("\n"); fflush(stdout); MPI_Abort(MPI_COMM_WORLD, 3); } } while (0)

static int tag(int step, int src, int k) { return 1000 * (step + 1) + 10 * src + k; }
static int payload(int step, int src, int k, int j) { return step * 1000000 + (k + 1) * 100000 + src * 100 + j; }

static MPI_Status preset(void) {
  MPI_Status s;
  memset(&s, 0, sizeof s);
  s.MPI_SOURCE = s.MPI_TAG = s.MPI_ERROR = -12345;
  return s;
}
static int is_preset(const MPI_Status *s) { return s->MPI_SOURCE == -12345 && s->MPI_TAG == -12345 && s->MPI_ERROR == -12345; }
static int count_of(const MPI_Status *s) { int c = -1; MPI_Get_count(s, MPI_INT, &c); return c; }
static int error_class(int rc) { int c = -1; CHECK(MPI_Error_class(rc, &c), "MPI_Error_class"); return c; }

static MPI_Request raw_irecv(MPI_Comm c, int *buf, int n, int src, int t) {
  MPI_Request r = MPI_REQUEST_NULL;
  CHECK(MPI_Irecv(buf, n, MPI_INT, src, t, c, &r), "MPI_Irecv");
  ASSERT(r != MPI_REQUEST_NULL, "Irecv wrote the request");
  return r;
}

/* The sends of one step; buffers live until `sends_wait`. */
#define MAXS 32
struct sends { MPI_Comm c; int n; MPI_Request r[MAXS]; int *b[MAXS]; };
static void sends_push(struct sends *s, const int *vals, int n, int dest, int t) {
  int *b = malloc(sizeof(int) * (size_t)n);
  memcpy(b, vals, sizeof(int) * (size_t)n);
  s->b[s->n] = b;
  CHECK(MPI_Isend(b, n, MPI_INT, dest, t, s->c, &s->r[s->n]), "MPI_Isend");
  s->n++;
}
static void sends_wait(struct sends *s) {
  for (int i = 0; i < s->n; i++) CHECK(MPI_Wait(&s->r[i], MPI_STATUS_IGNORE), "MPI_Wait on a send");
  for (int i = 0; i < s->n; i++) free(s->b[i]);
  s->n = 0;
}
static void send_one(struct sends *s, int step, int k) {
  int v[3];
  for (int j = 0; j <= k; j++) v[j] = payload(step, rank, k, j);
  sends_push(s, v, k + 1, next, tag(step, rank, k));
}

static int bufs[3][3];
static void post_receives(int step, MPI_Request *r) {
  memset(bufs, 0, sizeof bufs);
  for (int k = 0; k < 3; k++) r[k] = raw_irecv(host, bufs[k], k + 1, prev, tag(step, prev, k));
}
static void check_element(const char *what, int step, int k, const MPI_Status *s) {
  ASSERT(s->MPI_SOURCE == prev, "%s: source of message %d", what, k);
  ASSERT(s->MPI_TAG == tag(step, prev, k), "%s: tag of message %d", what, k);
  ASSERT(count_of(s) == k + 1, "%s: count of message %d", what, k);
  for (int j = 0; j <= k; j++) ASSERT(bufs[k][j] == payload(step, prev, k, j), "%s: payload of message %d", what, k);
}

static void step6(const char *variant) {
  /* ErrorsReturn::set: WORLD then SELF, saving the old handlers. */
  MPI_Comm cs[2] = {MPI_COMM_WORLD, MPI_COMM_SELF};
  MPI_Errhandler saved[2];
  for (int i = 0; i < 2; i++) {
    CHECK(MPI_Comm_get_errhandler(cs[i], &saved[i]), "MPI_Comm_get_errhandler");
    CHECK(MPI_Comm_set_errhandler(cs[i], MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
  }
  MPI_Comm dup;
  CHECK(MPI_Comm_dup(host, &dup), "MPI_Comm_dup");
  CHECK(MPI_Comm_set_errhandler(dup, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
  int ok_tag = tag(8, prev, 0), bad_tag = tag(8, prev, 1);
  int fits[2] = {0, 0}, small[1] = {0};
  MPI_Request rreqs[2];
  rreqs[0] = raw_irecv(dup, fits, 2, prev, ok_tag);
  rreqs[1] = raw_irecv(dup, small, 1, prev, bad_tag);
  struct sends s = {dup, 0, {0}, {0}};
  int a[2] = {7, 8}, b[3] = {1, 2, 3};
  sends_push(&s, a, 2, next, tag(8, rank, 0));
  sends_push(&s, b, 3, next, tag(8, rank, 1));
  if (strcmp(variant, "gs") == 0) {
    for (int i = 0; i < 2; i++) {
      long spins = 0;
      for (;;) {
        int flag = -1;
        MPI_Status st = preset();
        int rc2 = MPI_Request_get_status(rreqs[i], &flag, &st);
        spins++;
        if (flag) { P("STEP6 request %d done rc %d after %ld spins", i, rc2, spins); break; }
      }
    }
  }
  MPI_Status statuses[2] = {preset(), preset()};
  int rc;
  if (strcmp(variant, "ta") == 0) {
    P("STEP6 before Testall loop");
    for (;;) {
      int flag = -1;
      rc = MPI_Testall(2, rreqs, &flag, statuses);
      if (flag || rc != MPI_SUCCESS) break;
    }
    P("STEP6 after Testall rc %d", rc);
  } else {
    P("STEP6 before Waitall");
    rc = MPI_Waitall(2, rreqs, statuses);
    P("STEP6 after Waitall rc %d", rc);
  }
  ASSERT(rc != MPI_SUCCESS, "Waitall with a truncated receive");
  ASSERT(error_class(rc) == MPI_ERR_IN_STATUS, "class of rc");
  ASSERT(fits[0] == 7 && fits[1] == 8, "the receive that fits");
  ASSERT(statuses[0].MPI_SOURCE == prev, "ok element source");
  ASSERT(statuses[0].MPI_TAG == ok_tag, "ok element tag");
  ASSERT(statuses[0].MPI_ERROR == MPI_SUCCESS, "ok element MPI_ERROR (got %d)", statuses[0].MPI_ERROR);
  ASSERT(statuses[1].MPI_ERROR != MPI_SUCCESS, "truncated element MPI_ERROR");
  ASSERT(error_class(statuses[1].MPI_ERROR) == MPI_ERR_TRUNCATE, "class of the truncated element's MPI_ERROR");
  if (strcmp(variant, "bar") == 0) MPI_Barrier(host);
  sends_wait(&s);
  /* Rust drop order: the duplicate, then the handlers (WORLD, SELF) put back and freed. */
  CHECK(MPI_Comm_free(&dup), "MPI_Comm_free");
  for (int i = 0; i < 2; i++) {
    MPI_Comm_set_errhandler(cs[i], saved[i]);
    MPI_Errhandler_free(&saved[i]);
  }
  P("STEP6 after block (dup freed)");
}

static void status_arrays(const char *variant) {
  MPI_Request r[3];
  struct sends s = {host, 0, {0}, {0}};

  /* Step 1, Waitall on three pre-set statuses. */
  {
    post_receives(1, r);
    for (int k = 0; k < 3; k++) send_one(&s, 1, k);
    MPI_Status st[3] = {preset(), preset(), preset()};
    CHECK(MPI_Waitall(3, r, st), "MPI_Waitall");
    for (int k = 0; k < 3; k++) {
      check_element("Waitall", 1, k, &st[k]);
      ASSERT(r[k] == MPI_REQUEST_NULL, "Waitall frees request %d", k);
    }
    sends_wait(&s);
  }
  MPI_Barrier(host);

  /* Step 2, Testall: no completion before any send, then the same checks. */
  {
    post_receives(2, r);
    MPI_Status st[3];
    for (;;) {
      st[0] = st[1] = st[2] = preset();
      int flag = -1;
      CHECK(MPI_Testall(3, r, &flag, st), "MPI_Testall");
      if (flag) break;
      ASSERT(is_preset(&st[0]) && is_preset(&st[1]) && is_preset(&st[2]), "Testall without completion leaves the statuses");
      if (s.n == 0) {
        MPI_Barrier(host);
        for (int k = 0; k < 3; k++) send_one(&s, 2, k);
      }
    }
    ASSERT(s.n != 0, "the first Testall ran before any send");
    for (int k = 0; k < 3; k++) {
      check_element("Testall", 2, k, &st[k]);
      ASSERT(r[k] == MPI_REQUEST_NULL, "Testall frees request %d", k);
    }
    sends_wait(&s);
  }
  MPI_Barrier(host);

  /* Step 3, Waitsome and Testsome; only message 2 first, then a handshake. */
  for (int pass = 0; pass < 2; pass++) {
    int step = pass == 0 ? 3 : 4, use_test = pass == 1;
    const char *what = use_test ? "Testsome" : "Waitsome";
    post_receives(step, r);
    send_one(&s, step, 2);
    int done[3] = {0, 0, 0}, round = 0;
    while (!(done[0] && done[1] && done[2])) {
      MPI_Status st[3] = {preset(), preset(), preset()};
      int outcount = -1, idx[3] = {-1, -1, -1};
      int rc = use_test ? MPI_Testsome(3, r, &outcount, idx, st) : MPI_Waitsome(3, r, &outcount, idx, st);
      CHECK(rc, what);
      ASSERT(outcount != MPI_UNDEFINED && outcount >= 0 && outcount <= 3, "%s: outcount %d", what, outcount);
      if (outcount == 0) {
        ASSERT(use_test, "%s returned no completion", what);
        continue;
      }
      if (round == 0) {
        ASSERT(outcount == 1 && idx[0] == 2, "%s: first round completes message 2", what);
        ASSERT(is_preset(&st[1]) && is_preset(&st[2]), "%s: statuses past outcount untouched", what);
      }
      for (int j = 0; j < outcount; j++) {
        int k = idx[j];
        ASSERT(k >= 0 && k < 3 && !done[k], "%s: index %d", what, k);
        done[k] = 1;
        check_element(what, step, k, &st[j]);
        ASSERT(r[k] == MPI_REQUEST_NULL, "%s frees request %d", what, k);
      }
      if (round == 0) {
        unsigned char token = 0, token_in = 0;
        CHECK(MPI_Sendrecv(&token, 0, MPI_UINT8_T, prev, 999, &token_in, 0, MPI_UINT8_T, next, 999, host, MPI_STATUS_IGNORE), "MPI_Sendrecv handshake");
        send_one(&s, step, 0);
        send_one(&s, step, 1);
      }
      round++;
    }
    sends_wait(&s);
    MPI_Barrier(host);
  }

  /* Step 4, Waitany and Testany. */
  for (int pass = 0; pass < 2; pass++) {
    int step = pass == 0 ? 5 : 6, use_test = pass == 1;
    const char *what = use_test ? "Testany" : "Waitany";
    post_receives(step, r);
    for (int k = 0; k < 3; k++) send_one(&s, step, k);
    int done[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) {
      int index;
      MPI_Status st;
      for (;;) {
        st = preset();
        index = -1;
        int flag = 1;
        int rc = use_test ? MPI_Testany(3, r, &index, &flag, &st) : MPI_Waitany(3, r, &index, &st);
        CHECK(rc, what);
        if (flag) break;
        ASSERT(is_preset(&st), "%s without completion", what);
      }
      ASSERT(index >= 0 && index < 3 && !done[index], "%s: index %d", what, index);
      done[index] = 1;
      check_element(what, step, index, &st);
      ASSERT(r[index] == MPI_REQUEST_NULL, "%s frees request %d", what, index);
    }
    if (!use_test) {
      MPI_Status st = preset();
      int index = -1;
      CHECK(MPI_Waitany(3, r, &index, &st), "MPI_Waitany on null requests");
      ASSERT(index == MPI_UNDEFINED, "Waitany over null requests: index");
      ASSERT(st.MPI_SOURCE == MPI_ANY_SOURCE && st.MPI_TAG == MPI_ANY_TAG && count_of(&st) == 0, "empty status");
    }
    sends_wait(&s);
    MPI_Barrier(host);
  }

  /* Step 5, Waitall with MPI_STATUSES_IGNORE. */
  {
    post_receives(7, r);
    for (int k = 0; k < 3; k++) send_one(&s, 7, k);
    CHECK(MPI_Waitall(3, r, MPI_STATUSES_IGNORE), "MPI_Waitall with STATUSES_IGNORE");
    for (int k = 0; k < 3; k++) {
      for (int j = 0; j <= k; j++) ASSERT(bufs[k][j] == payload(7, prev, k, j), "STATUSES_IGNORE payload %d", k);
      ASSERT(r[k] == MPI_REQUEST_NULL, "STATUSES_IGNORE request %d", k);
    }
    sends_wait(&s);
  }
  MPI_Barrier(host);

  /* Step 6. */
  step6(variant);
  MPI_Barrier(host);

  /* Step 7, Waitall over 20 requests on the host comm. */
  {
    enum { MANY = 20 };
    int b[MANY];
    MPI_Request rr[MANY];
    for (int k = 0; k < MANY; k++) { b[k] = 0; rr[k] = raw_irecv(host, &b[k], 1, prev, 20000 + k); }
    for (int k = 0; k < MANY; k++) { int v = 9000000 + rank * 100 + k; sends_push(&s, &v, 1, next, 20000 + k); }
    MPI_Status st[MANY];
    for (int k = 0; k < MANY; k++) st[k] = preset();
    CHECK(MPI_Waitall(MANY, rr, st), "MPI_Waitall over many requests");
    for (int k = 0; k < MANY; k++) {
      ASSERT(st[k].MPI_SOURCE == prev && st[k].MPI_TAG == 20000 + k && count_of(&st[k]) == 1, "many: status %d", k);
      ASSERT(b[k] == 9000000 + prev * 100 + k, "many: payload %d", k);
      ASSERT(rr[k] == MPI_REQUEST_NULL, "many: request %d", k);
    }
    sends_wait(&s);
  }
}

int main(int argc, char **argv) {
  const char *variant = argc > 1 ? argv[1] : "plain";
  if (strcmp(variant, "plain") && strcmp(variant, "gs") && strcmp(variant, "bar") && strcmp(variant, "ta")) {
    fprintf(stderr, "variant: plain | gs | bar | ta\n");
    return 64;
  }
  /* WAH_THREAD=single requests MPI_THREAD_SINGLE; anything else FUNNELED, as the Rust binary. */
  const char *tl = getenv("WAH_THREAD");
  int requested = (tl && strcmp(tl, "single") == 0) ? MPI_THREAD_SINGLE : MPI_THREAD_FUNNELED;
  int provided = 0;
  if (MPI_Init_thread(NULL, NULL, requested, &provided) != MPI_SUCCESS) return 1;
  CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &host), "MPI_Comm_dup");
  MPI_Comm_rank(host, &rank);
  MPI_Comm_size(host, &size);
  if (size < 2) { P("needs 2 ranks"); MPI_Abort(MPI_COMM_WORLD, 1); }
  next = (rank + 1) % size;
  prev = (rank + size - 1) % size;
  if (rank == 0) {
    char v[MPI_MAX_LIBRARY_VERSION_STRING];
    int len = 0;
    MPI_Get_library_version(v, &len);
    for (int i = 0; i < len; i++) if (v[i] == '\n') v[i] = ' ';
    P("library: %.120s; variant %s; %d ranks; provided %d", v, variant, size, provided);
  }
  MPI_Barrier(host);
  status_arrays(variant);
  P("status_arrays: ok");
  MPI_Barrier(host);
  CHECK(MPI_Comm_free(&host), "MPI_Comm_free");
  MPI_Finalize();
  return 0;
}
