#ifndef TORCHBENCH_ALLOCATOR_HOOKS_H
#define TORCHBENCH_ALLOCATOR_HOOKS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All symbols are optional. Pointers and strings are borrowed for one call. */
void tb_iteration_begin(uint64_t index, const char *phase, const char *test, int64_t rank);
void tb_iteration_end(uint64_t index, const char *phase, const char *test, int64_t rank);
void tb_forward_begin(void);
void tb_forward_end(void);
void tb_backward_begin(void);
void tb_backward_end(void);
void tb_optimize_begin(void);
void tb_optimize_end(void);

void tb_module_forward_begin(uint64_t id, const char *name, const char *type_name);
void tb_module_forward_end(uint64_t id, const char *name, const char *type_name);
void tb_module_backward_begin(uint64_t id, const char *name, const char *type_name);
void tb_module_backward_end(uint64_t id, const char *name, const char *type_name);

void tb_operator_begin(const char *name);
void tb_operator_end(const char *name);

typedef struct {
    uint64_t id;
    const void *storage;
    const void *data;
    uint64_t nbytes;
    const char *device;
    const char *dtype;
    uint64_t ndim;
    const int64_t *shape;
} tb_tensor_info;

void tb_tensor_create(const tb_tensor_info *tensor);
void tb_tensor_destroy(uint64_t id);
void tb_tensor_input(const tb_tensor_info *tensor);
void tb_tensor_output(const tb_tensor_info *tensor);

#ifdef __cplusplus
}
#endif
#endif
