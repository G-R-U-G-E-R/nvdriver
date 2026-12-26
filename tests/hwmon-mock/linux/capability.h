#include "linux_mock.h"
#define CAP_SYS_ADMIN 21
static bool mock_admin;
static inline bool capable(int cap) { return cap == CAP_SYS_ADMIN && mock_admin; }
