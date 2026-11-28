from fractions import Fraction
import math
import unittest

import openqasm3
from qiskit import QuantumCircuit
from qiskit.circuit.library import CCXGate, CCZGate, CPhaseGate, CSGate, CSdgGate, CU1Gate

from qasmviz_source_costs import original_costs
from test_expected_costs import HEADER, circuit_costs, expected


class MultiQubitTCostTests(unittest.TestCase):
    def test_feedback_counts_and_depth_use_the_ancilla_free_decompositions(self):
        for op, t_count, t_depth in (
                (CSGate(), 3, 2), (CSdgGate(ctrl_state=0), 3, 2),
                (CPhaseGate(-math.pi/2), 3, 2), (CU1Gate(math.pi/2, ctrl_state=0), 3, 2),
                (CCXGate(), 7, 4), (CCZGate(ctrl_state=2), 7, 4)):
            with self.subTest(op=op.name):
                n = op.num_qubits
                circuit = QuantumCircuit(n + 1, 1)
                circuit.h(n)
                circuit.measure(n, 0)
                with circuit.if_test((circuit.clbits[0], True)):
                    circuit.append(op, range(n))
                result = circuit_costs(circuit)
                self.assertEqual(expected(result, 't-count'), Fraction(t_count, 2))
                self.assertEqual(result['depth-bounds']['t-depth'], {'lower': 0, 'upper': t_depth})
                self.assertEqual(Fraction(**result['expected-depths']['t-depth']), Fraction(t_depth, 2))
                self.assertEqual(expected(result, 'gate-counts', op.name), Fraction(1, 2))

    def test_logical_gate_counts_and_exact_phase_feedback_in_source(self):
        body = """qubit[4] q; int n; bit b; h q[0]; h q[1]; cp(pi/2) q[0],q[1];
h q[1]; b=measure q[1]; if(b){negctrl @ cx q[0],q[2],q[3];}"""
        result = original_costs(openqasm3.parse(HEADER + body))
        # P(b=1)=1/2 * |(1-i)/2|^2=1/4.
        self.assertEqual(expected(result, 'gate-counts', 'ccx_o2'), Fraction(1, 4))
        self.assertEqual(expected(result, 't-count'), 3 + Fraction(7, 4))
        self.assertEqual(result['2q-count'], {'lower': 1, 'upper': 1})

    def test_fixed_prefix_uses_t_layers_on_the_actual_wires(self):
        # The first CS can do its two local T gates in parallel. The CCX
        # acts on separate wires and both finish before the first readout.
        program = openqasm3.parse(HEADER + """qubit[6] q; int n;
ctrl @ s q[0],q[1]; ccx q[2],q[3],q[4]; if(n==1){x q[5];}""")
        result = original_costs(program)
        self.assertEqual(result['t-count'], {'lower': 10, 'upper': 10})
        self.assertEqual(result['t-depth'], 4)

    def test_custom_cost_callbacks_and_opaque_names_keep_their_own_weights(self):
        from qiskit.circuit import Gate
        from qasmviz_circuit_costs import collect_circuit_dynamic_costs
        for op, weight in ((CPhaseGate(math.pi), 3), (Gate('ccx', 3, []), 7)):
            def assigned(operation):
                return weight if operation.name == op.name else 0
            for in_branch in (False, True):
                circ = QuantumCircuit(op.num_qubits + 1, 1)
                if not in_branch:
                    circ.append(op, range(op.num_qubits))
                circ.h(op.num_qubits)
                circ.measure(op.num_qubits, 0)
                with circ.if_test((circ.clbits[0], True)):
                    if in_branch:
                        circ.append(op, range(op.num_qubits))
                    else:
                        circ.x(0)
                result = collect_circuit_dynamic_costs(circ, assigned)
                self.assertEqual(result['depth-bounds']['t-depth']['upper'], weight)
