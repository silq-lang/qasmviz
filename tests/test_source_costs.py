import json
from pathlib import Path
import subprocess
import sys
import unittest

import openqasm3

from qasmviz_source_costs import original_costs


ROOT = Path(__file__).resolve().parents[1]
HEADER = 'include "stdgates.inc"; '


class OriginalSourceCostTests(unittest.TestCase):
    def test_original_integer_feedback_circuit_without_a_target(self):
        source = ROOT / 'tests/conformance/classical-dataflow.qasm'
        for flag in ('--cost', '--json'):
            result = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), flag, str(source)],
                                    capture_output=True, text=True, check=True)
            if flag == '--cost':
                self.assertIn('gate-count: 2 + 1/2', result.stdout)
            else:
                report = json.loads(result.stdout)
                self.assertEqual(report['expected-counts']['gate-count'], {'numerator': 5, 'denominator': 2})
                self.assertEqual(report['expected-counts']['measurements'], {'numerator': 3, 'denominator': 2})
                self.assertEqual(report['gate-counts']['x'], {'lower': 0, 'upper': 1})

    def test_source_gate_counts_precede_any_clifford_decomposition(self):
        program = openqasm3.parse(HEADER + 'qubit q; int i=2; if(i==2){x q; y q; z q;}')
        report = original_costs(program)
        self.assertEqual(set(report['gate-counts']), {'x', 'y', 'z'})
        self.assertEqual(report['expected-counts']['gate-count'], {'numerator': 3, 'denominator': 1})

    def test_analysis_can_give_bounds_even_if_expectation_is_hard(self):
        program = openqasm3.parse(HEADER + 'qubit q; bit b; int n; while(b){t q;}')
        report = original_costs(program)
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': None})
        self.assertIsNone(report['expected-counts']['t-count'])

    def test_unsupported_semantics_are_not_given_a_source_cost(self):
        for body in ('unknown q[0];', 'rz(pi/7) q[0];', 'gate f a { t a; } f q[0];',
                     'cx q[0],q[0];', 'cx q[0];', 'x missing;', 'x q[2];',
                     'bit b; b=measure q;', 'missing=measure q[0];', 'ctrl @ x q[0],q[1];', 'include "other.inc";'):
            with self.subTest(body=body):
                program = openqasm3.parse(HEADER + 'qubit[2] q; int n; ' + body)
                self.assertIsNone(original_costs(program))

    def test_multiple_files_preserve_input_order(self):
        a = ROOT / 'tests/conformance/bell.qasm'
        b = ROOT / 'tests/conformance/classical-dataflow.qasm'
        result = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), '--json', str(a), str(b)],
                                capture_output=True, text=True, check=True)
        self.assertEqual([row['file'] for row in json.loads(result.stdout)], [str(a), str(b)])
