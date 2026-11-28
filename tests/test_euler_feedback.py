from fractions import Fraction
import math
import unittest

import openqasm3
from qiskit import QuantumCircuit
from qiskit.circuit.library import U2Gate, U3Gate, UGate
from qiskit.quantum_info import Operator
from qiskit_qasm3_import import parse

from qasmviz_expected import euler_model
from qasmviz_source_costs import original_costs
from test_expected_costs import HEADER, circuit_costs, expected


class EulerFeedbackTests(unittest.TestCase):
    def test_euler_order_and_signs_match_standard_unitaries(self):
        for gate in (U2Gate, U3Gate, UGate):
            for k in range(8):
                angles = [k * math.pi/4, -math.pi/4, math.pi/2]
                op = gate(*(angles[:2] if gate is U2Gate else angles))
                events, count = euler_model(op.name, (0,), op.params)
                circ = QuantumCircuit(1)
                for event in events:
                    getattr(circ, event.value[0])(*event.wires)
                self.assertTrue(Operator(circ).equiv(Operator(op)))
                self.assertEqual(count, sum(g.operation.name in ('t', 'tdg') for g in circ.data))

    def test_euler_gates_control_rational_measurement_feedback(self):
        for gate in ('U(pi/2, pi/4, pi/2)', 'u3(pi/2, pi/4, pi/2)', 'u2(pi/4, pi/2)'):
            body = 'qubit q; bit b; ' + gate + ' q; b=measure q; if(b){t q;}'
            for report in (original_costs(openqasm3.parse(HEADER + 'int n; ' + body)), circuit_costs(parse(HEADER + body))):
                self.assertEqual(expected(report, 'gate-counts', 't'), Fraction(1, 2))
                self.assertEqual(expected(report, 't-count'), Fraction(3, 2))

    def test_unknown_euler_angle_preserves_provable_z_measurement(self):
        body = 'int n=2; qubit q; bit b; x q; U(0,n,pi/7) q; b=measure q; if(b){t q;}'
        result = original_costs(openqasm3.parse(HEADER + body))
        self.assertEqual(expected(result, 'gate-counts', 't'), 1)
        self.assertIsNone(expected(result, 't-count'))
