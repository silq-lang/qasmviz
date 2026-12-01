include "stdgates.inc";
def primitive_wrap_circuit_wrapped_circuit_fwd0(qubit q0, qubit q1, qubit q2, qubit q3) {
	bit m0;
	h q3;
	cx q0, q3;
	p(0.7853981633974483) q3;
	cx q1, q3;
	p(-0.7853981633974483) q3;
	cx q0, q3;
	p(0.7853981633974483) q3;
	cx q1, q3;
	p(-0.7853981633974483) q3;
	h q3;
	p(-1.5707963267948966) q3;
	cx q3, q2;
	h q3;
	m0 = measure q3;
	reset q3;
	if (m0) {
		cp(3.141592653589793) q0, q1;
	}
}

def primitive_wrap_circuit_wrapped_circuit_fwd0_2(qubit q0, qubit q1, qubit q2, qubit q3, qubit q4, qubit q5, qubit q6, qubit q7, qubit q8, qubit q9, qubit q10) {
	bit m0;
	bit m1;
	bit m2;
	x q0;
	x q1;
	h q6;
	x q6;
	p(0.7853981633974483) q6;
	cx q0, q6;
	p(-0.7853981633974483) q6;
	x q6;
	p(0.7853981633974483) q6;
	cx q0, q6;
	p(-0.7853981633974483) q6;
	h q6;
	p(-1.5707963267948966) q6;
	x q6;
	negctrl @ x q6, q7;
	cx q7, q8;
	cx q1, q9;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q8, q9, q5, q10);
	cx q1, q9;
	cx q7, q8;
	negctrl @ x q6, q7;
	cx q6, q1;
	h q6;
	m0 = measure q6;
	reset q6;
	x q5;
	h q6;
	cx q5, q6;
	p(0.7853981633974483) q6;
	cx q2, q6;
	p(-0.7853981633974483) q6;
	cx q5, q6;
	p(0.7853981633974483) q6;
	cx q2, q6;
	p(-0.7853981633974483) q6;
	h q6;
	p(-1.5707963267948966) q6;
	cx q5, q2;
	cx q6, q7;
	cx q3, q8;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q7, q8, q4, q9);
	cx q3, q8;
	cx q6, q7;
	cx q6, q3;
	cx q6, q0;
	h q6;
	m1 = measure q6;
	reset q6;
	if (m1) {
		p(3.141592653589793) q0;
	}
	negctrl @ x q2, q6;
	cx q6, q7;
	cx q5, q8;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q7, q8, q0, q9);
	cx q5, q8;
	cx q6, q7;
	if (m1) {
		p(3.141592653589793) q0;
	}
	negctrl @ x q2, q6;
	h q5;
	m2 = measure q5;
	reset q5;
	if (m0) {
		p(3.141592653589793) q2;
	}
	if (m2) {
		p(3.141592653589793) q3;
	}
	cx q1, q5;
	cx q2, q6;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q5, q6, q3, q7);
	cx q1, q5;
	cx q2, q6;
	x q3;
	x q2;
	x q5;
	cx q0, q6;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q6, q5, q2, q7);
	cx q0, q6;
	x q5;
	negctrl @ x q2, q5;
	cx q5, q6;
	cx q1, q7;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q6, q7, q3, q8);
	cx q1, q7;
	cx q5, q6;
	negctrl @ x q2, q5;
	if (m0) {
		p(3.141592653589793) q2;
	}
	if (m2) {
		p(3.141592653589793) q3;
	}
	cx q1, q5;
	cx q2, q6;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q5, q6, q3, q7);
	cx q1, q5;
	cx q2, q6;
	x q3;
	x q2;
	x q5;
	cx q0, q6;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q6, q5, q2, q7);
	cx q0, q6;
	x q5;
	negctrl @ x q2, q5;
	cx q5, q6;
	cx q1, q7;
	primitive_wrap_circuit_wrapped_circuit_fwd0(q6, q7, q3, q8);
	cx q1, q7;
	cx q5, q6;
	negctrl @ x q2, q5;
}

qubit[11] q;

primitive_wrap_circuit_wrapped_circuit_fwd0_2(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10]);

