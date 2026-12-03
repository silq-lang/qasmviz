use rsgridsynth::{config::config_from_theta_epsilon, gridsynth::gridsynth_gates};
use std::{panic::catch_unwind, ptr};

/// Write a verified Rz decomposition in matrix-product order (rightmost first).
///
/// The caller owns `output`, which must have space for `capacity` bytes.
/// The output contains ASCII gates and has no NUL terminator.
#[no_mangle]
pub unsafe extern "C" fn qasmviz_gridsynth(
    angle: f64,
    epsilon: f64,
    output: *mut u8,
    capacity: usize,
) -> isize {
    if !angle.is_finite() || !epsilon.is_finite() || !(1e-16..=1.0).contains(&epsilon) || output.is_null() {
        return -1;
    }
    let result = catch_unwind(|| {
        let mut config = config_from_theta_epsilon(angle, epsilon, 777, false, false)
            .with_compute_error(true);
        let result = gridsynth_gates(&mut config);
        if result.is_correct != Some(true) || result.gates.len() > capacity {
            return -1;
        }
        let gates = result.gates.as_bytes();
        // Safety: the caller provides the output slice. Rust retains no pointer.
        unsafe { ptr::copy_nonoverlapping(gates.as_ptr(), output, gates.len()) };
        gates.len() as isize
    });
    result.unwrap_or(-1)
}
