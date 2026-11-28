import unittest

import openqasm3
from qiskit_qasm3_import import parse

from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_qasm3 import compile_clifford_t_source_with_ast
from test_expected_costs import circuit_costs, HEADER, ROOT


class DynamicDepthTests(unittest.TestCase):
    def test_adder_has_t_depth_18_on_every_path(self):
        source = (ROOT / 'tests/circuits/adder-31.qasm').read_text()
        _, compiled = compile_clifford_t_source_with_ast(source, optimization_level=0)
        for report in (collect_dynamic_costs(compiled), circuit_costs(parse(source))):
            self.assertEqual(report['t-depth'], 18)
            self.assertEqual(report['t-count'], {'lower': 36, 'upper': 36})

    def test_barriers_synchronize_only_their_operands(self):
        for operands, answer in (('q[0]', 2), ('q[0],q[1]', 3)):
            source = ('qubit[2] q; bit b; t q[0]; t q[0]; barrier ' + operands +
                      '; t q[1]; b=measure q[0]; if(b) { x q[1]; }')
            for report in (collect_dynamic_costs(openqasm3.parse(HEADER + source)),
                           circuit_costs(parse(HEADER + source))):
                self.assertEqual(report['t-depth'], answer)

    def test_equal_t_counts_on_different_critical_paths_do_not_prove_equal_depths(self):
        source = '''qubit[2] q; bit b; t q[0]; b=measure q[1];
if(b) { t q[0]; } else { t q[1]; }'''
        report = collect_dynamic_costs(openqasm3.parse(HEADER + source))
        self.assertEqual(report['t-count'], {'lower': 2, 'upper': 2})
        self.assertIsNone(report['t-depth'])

    def test_large_classical_loop_with_no_t_gates_has_zero_t_depth(self):
        source = 'qubit q; for int i in [0:1000000000000] { h q; }'
        self.assertEqual(collect_dynamic_costs(openqasm3.parse(HEADER + source))['t-depth'], 0)

    def test_feedback_waits_for_the_measurement_even_on_a_skipped_target(self):
        # q[1] cannot pass the guarded instruction until b is available.
        # q[2] has four independent layers that overlap this work.
        source = '''qubit[3] q; bit b; h q[0]; h q[0]; b=measure q[0];
if(b) { x q[1]; } x q[1]; h q[2]; h q[2]; h q[2]; h q[2];'''
        for report in (collect_dynamic_costs(openqasm3.parse(HEADER + source)),
                       circuit_costs(parse(HEADER + source))):
            self.assertEqual(report['depth-bounds']['depth'], {'lower': 4, 'upper': 5})
            self.assertEqual(report['depth-bounds']['t-depth'], {'lower': 0, 'upper': 0})

    def test_correlated_guards_get_conservative_depth_bounds(self):
        source = '''qubit[2] q; bit b; h q[0]; b=measure q[0];
if(b) { t q[0]; t q[0]; } if(!b) { t q[1]; t q[1]; }'''
        report = collect_dynamic_costs(openqasm3.parse(HEADER + source))
        for name, truth in (('depth', 4), ('t-depth', 2)):
            self.assertLessEqual(report['depth-bounds'][name]['lower'], truth)
            self.assertGreaterEqual(report['depth-bounds'][name]['upper'], truth)

    def test_explicit_delay_stops_unit_layer_analysis(self):
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.delay(12, 1)
            circuit.x(1)
        report = circuit_costs(circuit)
        self.assertNotIn('depth-bounds', report)
        self.assertIsNone(report['depth'])
