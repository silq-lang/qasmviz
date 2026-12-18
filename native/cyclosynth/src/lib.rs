use cyclosynth::synthesis::{angle::Angle, Synthesizer};
use std::{panic::catch_unwind, ptr, slice};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Input {
    radians: f64,
    numerator: i64,
    denominator: i64,
}

impl Input {
    fn angle(self) -> Option<Angle> {
        match self.denominator {
            0 if self.radians.is_finite() => Some(Angle::Rad(self.radians)),
            d if d > 0 => Some(Angle::PiRatio(self.numerator, d)),
            _ => None,
        }
    }
}

/// Return a verified matrix-product word for Rz or U3, up to global phase.
///
/// # Safety
/// The caller supplies `count` initialized inputs and an independent writable
/// output of `capacity` bytes. Neither buffer is retained.
#[no_mangle]
pub unsafe extern "C" fn qasmviz_cyclosynth(
    inputs: *const Input,
    count: usize,
    epsilon: f64,
    sqrt_t: bool,
    output: *mut u8,
    capacity: usize,
) -> isize {
    if inputs.is_null() || output.is_null() || !matches!(count, 1 | 3)
        || !(1e-48..=1.0).contains(&epsilon)
    {
        return -1;
    }
    // For phase-aligned unitaries the operator norm is 2 sin(theta/2)
    // and the channel distance is sin(theta).
    let tolerance = epsilon * (1.0 - epsilon * epsilon / 4.0).sqrt();
    let result = catch_unwind(|| {
        let args = unsafe { slice::from_raw_parts(inputs, count) };
        let synth = Synthesizer::new(tolerance, sqrt_t);
        let result = match args {
            [z] => synth.synthesize_rz(z.angle()?),
            [theta, phi, lambda] if tolerance >= if sqrt_t { 1e-8 } else { 1e-10 } => {
                synth.synthesize_u3(theta.angle()?, phi.angle()?, lambda.angle()?)
            }
            _ => None,
        }?;
        let gates = result.gates?;
        if !(0.0..=tolerance).contains(&result.distance) || gates.len() > capacity {
            return None;
        }
        unsafe { ptr::copy_nonoverlapping(gates.as_ptr(), output, gates.len()) };
        Some(gates.len() as isize)
    });
    result.ok().flatten().unwrap_or(-1)
}
