/* Prints Rust declarations for the PETSc ABI of one PETSC_ARCH. build.rs runs it. */
#include <petsc/private/petscimpl.h>
#include <stdio.h>

static const char *IntType(size_t size)
{
  return size == 4 ? "i32" : size == 8 ? "i64" : NULL;
}

static int Fail(const char *what)
{
  printf("compile_error!(\"petsc-sys does not support this PETSc configuration: %s\");\n", what);
  return 0;
}

int main(void)
{
  if (sizeof(PetscErrorCode) != sizeof(int) || sizeof(PetscDataType) != sizeof(int)) return Fail("enum size is not sizeof(int)");
  if (sizeof(PetscBool) != sizeof(bool)) return Fail("PetscBool is not bool");
  if (!IntType(sizeof(PetscInt)) || !IntType(sizeof(PetscCount)) || sizeof(PetscMPIInt) != 4) return Fail("integer size");
  if (sizeof(MPI_Comm) != 4 && sizeof(MPI_Comm) != 8) return Fail("MPI_Comm size");
#if defined(PETSC_USE_COMPLEX)
  return Fail("complex PetscScalar");
#endif

  printf("pub type PetscInt = %s;\n", IntType(sizeof(PetscInt)));
  printf("pub type PetscCount = %s;\n", IntType(sizeof(PetscCount)));
  printf("pub type PetscInt64 = i64;\n");
  printf("pub type PetscMPIInt = i32;\n");
#if defined(PETSC_USE_REAL_SINGLE)
  printf("pub type PetscReal = f32;\n");
#elif defined(PETSC_USE_REAL_DOUBLE)
  printf("pub type PetscReal = f64;\n");
#else
  return Fail("PetscReal precision");
#endif
  printf("pub type PetscScalar = PetscReal;\n");
  printf("pub type PetscErrorCode = ::core::ffi::c_int;\n");
  printf("pub type PetscErrorType = ::core::ffi::c_int;\n");
  printf("pub type PetscDataType = ::core::ffi::c_int;\n");
  printf("/// Opaque handle, passed by value only.\n");
  printf("pub type MPI_Comm = %s;\n", sizeof(MPI_Comm) == 4 ? "u32" : "u64");

  printf("pub const PETSC_SUCCESS: PetscErrorCode = %d;\n", (int)PETSC_SUCCESS);
  printf("pub const PETSC_ERR_ARG_WRONG: PetscErrorCode = %d;\n", (int)PETSC_ERR_ARG_WRONG);
  printf("pub const PETSC_ERR_ARG_OUTOFRANGE: PetscErrorCode = %d;\n", (int)PETSC_ERR_ARG_OUTOFRANGE);
  printf("pub const PETSC_ERR_ARG_INCOMP: PetscErrorCode = %d;\n", (int)PETSC_ERR_ARG_INCOMP);
  printf("pub const PETSC_ERR_ARG_BADPTR: PetscErrorCode = %d;\n", (int)PETSC_ERR_ARG_BADPTR);
  printf("pub const PETSC_ERR_ARG_NULL: PetscErrorCode = %d;\n", (int)PETSC_ERR_ARG_NULL);
  printf("pub const PETSC_ERR_RETURN: PetscErrorCode = %d;\n", (int)PETSC_ERR_RETURN);
  printf("pub const PETSC_ERROR_INITIAL: PetscErrorType = %d;\n", (int)PETSC_ERROR_INITIAL);
  printf("pub const PETSC_ERROR_REPEAT: PetscErrorType = %d;\n", (int)PETSC_ERROR_REPEAT);

  printf("pub const PETSC_CHAR: PetscDataType = %d;\n", (int)PETSC_CHAR);
  printf("pub const PETSC_SHORT: PetscDataType = %d;\n", (int)PETSC_SHORT);
  printf("pub const PETSC_FLOAT: PetscDataType = %d;\n", (int)PETSC_FLOAT);
  printf("pub const PETSC_DOUBLE: PetscDataType = %d;\n", (int)PETSC_DOUBLE);
  printf("pub const PETSC_INT32: PetscDataType = %d;\n", (int)PETSC_INT32);
  printf("pub const PETSC_INT64: PetscDataType = %d;\n", (int)PETSC_INT64);

  printf("pub const PETSC_USE_DEBUG: bool = %s;\n", PetscDefined(USE_DEBUG) ? "true" : "false");
  printf("pub const PETSC_VERSION: (u32, u32, u32) = (%d, %d, %d);\n", PETSC_VERSION_MAJOR, PETSC_VERSION_MINOR, PETSC_VERSION_SUBMINOR);
  printf("/// `PetscInt_FMT`, for use in `cstr!()`.\n#[macro_export]\nmacro_rules! petsc_int_fmt { () => { \"%s\" }; }\n", PetscInt_FMT);
  printf("/// `PRIxPTR`, for use in `cstr!()`.\n#[macro_export]\nmacro_rules! prixptr { () => { \"%s\" }; }\n", PRIxPTR);
  printf("/// `PetscCount_FMT`, for use in `cstr!()`.\n#[macro_export]\nmacro_rules! petsc_count_fmt { () => { \"%s\" }; }\n", PetscCount_FMT);
  printf("/// `PetscInt64_FMT`, for use in `cstr!()`.\n#[macro_export]\nmacro_rules! petsc_int64_fmt { () => { \"%s\" }; }\n", PetscInt64_FMT);
  return 0;
}
