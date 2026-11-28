from fractions import Fraction
import unittest
from unittest.mock import patch

import openqasm3
from qiskit import QuantumCircuit
from qiskit_qasm3_import import parse

from qasmviz_dynamic_costs import collect_dynamic_costs
from test_expected_costs import HEADER, circuit_costs, expected, source_costs


class RetryCostTests(unittest.TestCase):
    def test_geometric_mean_and_success_conditioned_quantum_output(self):
        result = source_costs("""qubit[2] q; bit done=false; bit copy;
while(!done) { reset q; h q[0]; cx q[0],q[1]; done=measure q[0]; }
copy=measure q[1]; if(copy){t q[1];}""")
        self.assertIsNone(result['resets']['upper'])
        self.assertEqual(expected(result, 'resets'), 4)
        self.assertEqual(expected(result, 'cx-count'), 2)
        self.assertEqual(expected(result, 'measurements'), 3)
        self.assertEqual(expected(result, 't-count'), 1)

    def test_quarter_success_probabilities_cost_four_trials(self):
        result = source_costs("""qubit[3] q; bit done=false;
while(!done) { reset q; h q[0]; h q[1]; ccx q[0],q[1],q[2]; done=measure q[2]; }""")
        self.assertEqual(expected(result, 'measurements'), 4)
        self.assertEqual(expected(result, 'resets'), 12)
        self.assertEqual(expected(result, 't-count'), 28)

    def test_random_entry_and_false_success_use_the_original_path_weight(self):
        result = source_costs("""qubit[2] q; bit repeat; h q[0]; repeat=measure q[0];
while(repeat) { reset q[1]; h q[1]; repeat=measure q[1]; } if(!repeat){t q[1];}""")
        self.assertEqual(expected(result, 'resets'), 1)
        self.assertEqual(expected(result, 'measurements'), 2)
        self.assertEqual(expected(result, 't-count'), 1)

    def test_skipped_loop_and_certainly_nonterminating_loop(self):
        for initial, count in (('true', 0), ('false', None)):
            result = source_costs(f'qubit q; bit done={initial}; while(!done) {{reset q; done=measure q;}}')
            self.assertEqual(expected(result, 'resets'), count)
            if count is None:
                self.assertIn('zero probability of terminating', result['expected-counts']['reason'])

    def test_live_data_wire_rejects_independent_trial_proof_before_probability_query(self):
        program = openqasm3.parse(HEADER + """qubit[2] q; bit done=false;
while(!done) {reset q[1]; h q[0]; cx q[0],q[1]; done=measure q[1];}""")
        with patch('qasmviz_expected.probability_one', side_effect=AssertionError('trial queried')):
            result = collect_dynamic_costs(program)
        self.assertIsNone(expected(result, 'resets'))
        self.assertIn('reset each qubit', result['expected-counts']['reason'])

    def test_reset_of_entangled_trial_wire_preserves_outside_marginal(self):
        result = source_costs("""qubit[2] q; bit done=false; bit m; h q[0]; cx q[0],q[1];
while(!done) {reset q[1]; h q[1]; done=measure q[1];}
h q[0]; m=measure q[0]; if(m){t q[0];}""")
        self.assertEqual(expected(result, 't-count'), Fraction(1, 2))


    def test_imported_and_source_retry_loops_agree_on_counts(self):
        source = """qubit[3] q; bit flag; bit m; flag=measure q[2];
while(!flag) {reset q[2]; reset q[0]; h q[2]; cx q[2],q[0]; flag=measure q[2];}
m=measure q[0]; if(m){t q[1];}"""
        raw, compiled = circuit_costs(parse(HEADER + source)), source_costs(source)
        for name, want in (('resets', 4), ('measurements', 4), ('cx-count', 2), ('t-count', 1)):
            self.assertEqual(expected(raw, name), want)
            self.assertEqual(expected(compiled, name), want)

    def test_qiskit_writes_the_same_guard_and_rejects_live_data(self):
        for wrong_bit in (True, False):
            q = QuantumCircuit(2, 2)
            q.store(q.clbits[1], True)
            with q.while_loop((q.clbits[1], True)):
                q.reset(1)
                q.h(0)
                q.cx(0, 1)
                q.measure(1, int(not wrong_bit))
            report = circuit_costs(q)
            self.assertIsNone(expected(report, 'resets'))
            self.assertIn('write the guard' if wrong_bit else 'reset each qubit',
                          report['expected-counts']['reason'])

    def test_qiskit_retry_can_be_skipped_or_have_zero_exit_probability(self):
        for entering, want in ((False, 0), (True, None)):
            q = QuantumCircuit(1, 1)
            q.store(q.clbits[0], entering)
            with q.while_loop((q.clbits[0], True)):
                q.reset(0)
                q.x(0)
                q.measure(0, 0)
            self.assertEqual(expected(circuit_costs(q), 'resets'), want)
