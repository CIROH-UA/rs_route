#ifndef MUSKINGUMCUNGE_H
#define MUSKINGUMCUNGE_H

#include <stdbool.h>
#include <stddef.h>

// BA: MC kern input struct. Added to better match the Rust FFI we use with everything else
// Field order must match MuskingumCungeInput on the Rust side.
typedef struct MC_input {
    float dt;
    float qup;
    float quc;
    float qdp;
    float ql;
    float dx;
    float bw;
    float tw;
    float twcc;
    float n;
    float ncc;
    float cs;
    float s0;
    float velp;     // unused; kept for layout parity with Rust/Fortran
    float depthp;
} MC_input;

// Field order must match MuskingumCungeResult on the Rust side.
typedef struct QVD {
    float qdc;
    float velc;
    float depthc;
    float ck;
    float cn;
    float X;
} QVD_float;

// Mirrored by const asserts in c_mc.rs.
_Static_assert(sizeof(MC_input) == 15 * 4, "MC_input layout");
_Static_assert(offsetof(MC_input, twcc) == 8 * 4, "MC_input layout");
_Static_assert(offsetof(MC_input, depthp) == 14 * 4, "MC_input layout");
_Static_assert(sizeof(QVD_float) == 6 * 4, "QVD_float layout");
_Static_assert(offsetof(QVD_float, ck) == 3 * 4, "QVD_float layout");
_Static_assert(offsetof(QVD_float, cn) == 4 * 4, "QVD_float layout");

void c_binding_c_mc_muskingum_cunge(const MC_input *input, QVD_float *rv, bool calculate_courant);

#endif
