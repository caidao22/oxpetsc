/* C helpers for values that are macros in some MPI or PETSc configurations */
#include <petsc/private/petscimpl.h>

MPI_Comm petscrs_comm_self(void)
{
  return PETSC_COMM_SELF;
}

PetscBool petscrs_check_pointer(const void *ptr, PetscDataType dtype)
{
  return PetscCheckPointer(ptr, dtype);
}
