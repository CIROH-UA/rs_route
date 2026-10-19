/// C implementation of Muskingum-Cunge routing.
///
/// A single-precision port of the Fortran t-route kernel (`muskingum_cunge.f90`);
/// results should match `TRouteModernized` to within float rounding.
use crate::kernel::muskingum::{MuskingumCungeInput, MuskingumCungeResult};

// Layout must match MC_input / QVD_float in muskingumcunge.h (asserted there too).
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<MuskingumCungeInput>() == 15 * 4);
    assert!(offset_of!(MuskingumCungeInput, tw_cc) == 8 * 4);
    assert!(offset_of!(MuskingumCungeInput, depthp) == 14 * 4);
    assert!(size_of::<MuskingumCungeResult>() == 6 * 4);
    assert!(offset_of!(MuskingumCungeResult, ck) == 3 * 4);
    assert!(offset_of!(MuskingumCungeResult, cn) == 4 * 4);
};

unsafe extern "C" {
    fn c_binding_c_mc_muskingum_cunge(
        input: *const MuskingumCungeInput,
        result: *mut MuskingumCungeResult,
        calculate_courant: bool,
    );
}

pub fn muskingum_cunge(
    input: &MuskingumCungeInput,
    calculate_courant: bool,
) -> MuskingumCungeResult {
    let mut result = MuskingumCungeResult::default();
    unsafe {
        c_binding_c_mc_muskingum_cunge(input, &mut result, calculate_courant);
    }
    result
}
