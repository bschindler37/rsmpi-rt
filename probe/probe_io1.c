#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int rank, size;
#define P(...) do { printf("rank %d: ", rank); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)
static int cls(int rc) { int c = -1; MPI_Error_class(rc, &c); return c; }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  char path[256];
  if (rank == 0) snprintf(path, sizeof path, "/tmp/rsmpi-probe-io1-%d-n%d", (int)getpid(), size);
  MPI_Bcast(path, 256, MPI_CHAR, 0, MPI_COMM_WORLD);
  char lib[MPI_MAX_LIBRARY_VERSION_STRING]; int ll; MPI_Get_library_version(lib, &ll);
  if (rank == 0) { lib[100] = 0; P("library: %s", lib); }

  /* 1 */
  MPI_Errhandler eh;
  int rc = MPI_File_get_errhandler(MPI_FILE_NULL, &eh);
  P("1 get_errhandler(FILE_NULL) rc=%d is_ERRORS_RETURN=%d is_ARE_FATAL=%d", rc, eh == MPI_ERRORS_RETURN, eh == MPI_ERRORS_ARE_FATAL);
  MPI_Errhandler_free(&eh);
  MPI_File_set_errhandler(MPI_FILE_NULL, MPI_ERRORS_RETURN);

  /* 2 */
  char p2[300]; snprintf(p2, sizeof p2, "%s.r%d", path, rank);
  rc = MPI_File_delete(p2, MPI_INFO_NULL);
  P("2a delete missing: rc!=0 %d class=%d (NO_SUCH_FILE=%d)", rc != 0, cls(rc), MPI_ERR_NO_SUCH_FILE);
  MPI_File fh;
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
  P("2 open create rc=%d", rc);
  MPI_File_set_size(fh, 16);
  MPI_File_close(&fh);
  P("2 close -> fh==FILE_NULL %d", fh == MPI_FILE_NULL);
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_CREATE | MPI_MODE_EXCL | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
  P("2b EXCL existing: rc!=0 %d class=%d (FILE_EXISTS=%d) fh==NULL %d", rc != 0, cls(rc), MPI_ERR_FILE_EXISTS, fh == MPI_FILE_NULL);
  if (rc == 0) MPI_File_close(&fh);

  /* 3 */
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
  P("3 open RDONLY rc=%d", rc);
  MPI_Offset sz = -1; MPI_File_get_size(fh, &sz);
  int am = -1; MPI_File_get_amode(fh, &am);
  rc = MPI_File_set_size(fh, 4);
  MPI_Offset sz2 = -1; MPI_File_get_size(fh, &sz2);
  P("3 RDONLY size=%lld amode_is_RDONLY=%d set_size rc!=0 %d class=%d (READ_ONLY=%d ACCESS=%d) size_after=%lld", (long long)sz, am == MPI_MODE_RDONLY, rc != 0, cls(rc), MPI_ERR_READ_ONLY, MPI_ERR_ACCESS, (long long)sz2);
  MPI_File_close(&fh);
  MPI_File_delete(p2, MPI_INFO_NULL);

  /* 4 */
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
  MPI_File_set_size(fh, 100);
  rc = MPI_File_preallocate(fh, 200);
  MPI_File_get_size(fh, &sz);
  P("4 preallocate(200) on 100: rc=%d size=%lld", rc, (long long)sz);
  MPI_File_set_size(fh, 64); MPI_File_sync(fh);

  /* 5 */
  MPI_Offset pos = -1, bo = -1;
  MPI_File_seek(fh, 10, MPI_SEEK_SET); MPI_File_get_position(fh, &pos); P("5 seek_set 10 -> %lld", (long long)pos);
  MPI_File_seek(fh, 5, MPI_SEEK_CUR); MPI_File_get_position(fh, &pos); P("5 seek_cur 5 -> %lld", (long long)pos);
  MPI_File_seek(fh, -4, MPI_SEEK_END); MPI_File_get_position(fh, &pos); P("5 seek_end -4 (default view, size 64) -> %lld", (long long)pos);
  MPI_File_set_size(fh, 100);
  rc = MPI_File_set_view(fh, 8, MPI_INT32_T, MPI_INT32_T, "native", MPI_INFO_NULL);
  MPI_File_get_position(fh, &pos); P("5 set_view rc=%d pos=%lld", rc, (long long)pos);
  MPI_File_seek(fh, 3, MPI_SEEK_SET); MPI_File_get_byte_offset(fh, 3, &bo); P("5 byte_offset(3) = %lld", (long long)bo);
  rc = MPI_File_seek(fh, -1, MPI_SEEK_END); MPI_File_get_position(fh, &pos); P("5 seek_end -1 view disp8 int32 size 100: rc=%d pos=%lld", rc, (long long)pos);
  MPI_Offset disp; MPI_Datatype et, ft; char dr[512]; memset(dr, 0, sizeof dr);
  rc = MPI_File_get_view(fh, &disp, &et, &ft, dr);
  P("5 get_view rc=%d disp=%lld et_is_int32=%d ft_is_int32=%d datarep=%s", rc, (long long)disp, et == MPI_INT32_T, ft == MPI_INT32_T, dr);
  MPI_Aint ext; MPI_File_get_type_extent(fh, MPI_INT32_T, &ext); P("5 type_extent(int32)=%ld", (long)ext);
  int fl = -1; MPI_File_set_atomicity(fh, 1); MPI_File_get_atomicity(fh, &fl); P("5 atomicity=%d", fl);
  MPI_File_set_atomicity(fh, 0);
  MPI_Info inf; rc = MPI_File_get_info(fh, &inf); int nk = -1; MPI_Info_get_nkeys(inf, &nk);
  P("5 get_info rc=%d nkeys=%d", rc, nk);
  rc = MPI_File_set_info(fh, inf); P("5 set_info(get_info) rc=%d", rc);
  MPI_Info_free(&inf); P("5 info_free -> INFO_NULL %d", inf == MPI_INFO_NULL);
  rc = MPI_File_set_info(MPI_FILE_NULL == fh ? fh : fh, MPI_INFO_NULL); P("5 set_info(INFO_NULL) rc=%d", rc);
  MPI_Group g; rc = MPI_File_get_group(fh, &g); int gs; MPI_Group_size(g, &gs); MPI_Group_free(&g);
  P("5 get_group rc=%d size=%d free->GROUP_NULL %d", rc, gs, g == MPI_GROUP_NULL);
  MPI_File_close(&fh);
  MPI_File_delete(p2, MPI_INFO_NULL);

  /* 6 APPEND on COMM_SELF, 24 bytes */
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_CREATE | MPI_MODE_RDWR, MPI_INFO_NULL, &fh);
  MPI_File_set_size(fh, 24); MPI_File_close(&fh);
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_RDWR | MPI_MODE_APPEND, MPI_INFO_NULL, &fh);
  pos = -1; if (rc == 0) MPI_File_get_position(fh, &pos);
  P("6 APPEND open rc=%d pos=%lld", rc, (long long)pos);
  if (rc == 0) MPI_File_close(&fh);
  MPI_File_delete(p2, MPI_INFO_NULL);

  /* 7 DELETE_ON_CLOSE on a shared file (all ranks) and on COMM_SELF */
  MPI_Barrier(MPI_COMM_WORLD);
  rc = MPI_File_open(MPI_COMM_WORLD, path, MPI_MODE_CREATE | MPI_MODE_RDWR | MPI_MODE_DELETE_ON_CLOSE, MPI_INFO_NULL, &fh);
  P("7 shared DOC open rc=%d exists=%d", rc, access(path, F_OK) == 0);
  MPI_Barrier(MPI_COMM_WORLD);
  rc = MPI_File_close(&fh);
  MPI_Barrier(MPI_COMM_WORLD);
  P("7 shared DOC close rc=%d exists_after=%d", rc, access(path, F_OK) == 0);
  rc = MPI_File_open(MPI_COMM_SELF, p2, MPI_MODE_CREATE | MPI_MODE_RDWR | MPI_MODE_DELETE_ON_CLOSE, MPI_INFO_NULL, &fh);
  int e1 = access(p2, F_OK) == 0;
  rc = MPI_File_close(&fh);
  P("7 self DOC exists_open=%d exists_after=%d", e1, access(p2, F_OK) == 0);
  unlink(path);
  MPI_Finalize();
  return 0;
}
