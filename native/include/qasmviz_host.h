#ifndef QASMVIZ_HOST_H
#define QASMVIZ_HOST_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Export this function from a shared library passed to --host-library.
 * arguments is a null-terminated JSON array, in declaration order.
 * On success return zero and set reply and reply_size to one JSON value.
 * The reply buffer must remain valid until the next call. Return a nonzero
 * status on failure. Calls are synchronous during ideal simulation.
 *
 * A void result uses null. Integers use JSON integers or decimal strings.
 * A scalar bit uses 0 or 1. Packed bits and sized angles use binary strings
 * with the low bit last.
 * An unsized angle is in radians. Reals may use "NaN", "Infinity" and
 * "-Infinity". Complex values have re and im fields. Durations have a unit
 * (ns or dt) and a value with integer numerator and denominator fields.
 *
 * Array arguments are objects with shape and nested values arrays. A null
 * cell is uninitialized. If any parameter is mutable, the reply is an
 * object with result and updates fields. The updates array follows the
 * argument order. Supply nested values for a mutable array to update it.
 * Use null for an unchanged array and for each non-mutable argument.
 */
int qasmviz_host_call_v1(const char *name, const char *arguments,
                        const char **reply, size_t *reply_size);

/*
 * Optional ideal simulation model for a pulse-only gate or readout. context
 * is a JSON object containing kind (gate or readout), grammar, the selected
 * defcal source in definition, qubits in operand order, arguments encoded
 * as above, and duration or null.
 *
 * Return a JSON object with unitary set to null for identity or to a square
 * matrix of complex values. The first quantum operand is the low bit of
 * matrix indices. For a readout include a measurement object with operand
 * (a zero-based operand index) and zero and one (the two typed results).
 * A named value-returning calibration can instead return a constant result.
 * A reset calibration resets the operand before applying its unitary.
 * Use reset set to false to apply only the unitary.
 * A delay calibration receives its duration in the context.
 * An inline cal block uses name "cal" and kind "inline". Its context has
 * the source in definition and visible scalar values in captures. The
 * model may supply qubits for its unitary and updates keyed by capture name.
 * A compile-time timing probe uses kind "duration". This query has no
 * execution effects and returns an object with duration or null.
 * A compile-time lowering query uses kind "unitary". This query has no
 * execution effects and returns the unitary for static arguments, operands,
 * and duration.
 * A compile-time named readout query uses kind "readout-lowering" with static
 * arguments and operands. It uses the readout reply format above. Return
 * the model without sampling a measurement or mutating host state.
 * The status and reply buffer follow the extern convention.
 */
int qasmviz_pulse_call_v1(const char *name, const char *context,
                         const char **reply, size_t *reply_size);

#ifdef __cplusplus
}
#endif

#endif
