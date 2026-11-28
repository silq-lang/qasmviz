import json
from pathlib import Path
import subprocess
import sys
import unittest

import openqasm3
from qiskit_qasm3_import import convert

from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_indices import prepare_import_indices
from qasmviz_qasm3 import SourceCompilationError, compile_clifford_t_source_with_ast


HEADER = 'include "stdgates.inc"; qubit[4] q; '
ROOT = Path(__file__).resolve().parents[1]


class RegisterIndexTests(unittest.TestCase):
    def test_inclusive_selection_matches_explicit_wire_order(self):
        for selector, expected in (('1:-1', [1, 2, 3]), ('-1:-1:0', [3, 2, 1, 0]),
                                   ('-1:-2:0', [3, 1]), ('0:2:-1', [0, 2]),
                                   ('{-1,0,-3}', [3, 0, 1]), ('2:1', [])):
            with self.subTest(selector=selector):
                program = openqasm3.parse(HEADER + f't q[{selector}];')
                prepare_import_indices(program)
                circ = convert(program)
                self.assertEqual([circ.find_bit(inst.qubits[0]).index for inst in circ.data], expected)

    def test_cli_keeps_inclusive_endpoints_on_both_compilation_paths(self):
        for options in ([], ['--clifford-t']):
            source = HEADER + 'bit b; t q[-1:-1:0]; b=measure q[-1]; if(b){t q[0];}'
            result = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), '--json', *options],
                                    input=source, text=True, capture_output=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report['t-count'], {'lower': 4, 'upper': 5})
            self.assertEqual(report['expected-counts']['t-count'], {'numerator': 4, 'denominator': 1})

    def test_negative_selectors_in_subroutine_arguments_and_measurement_targets(self):
        source = HEADER + """def setfirst(qubit[2] pair){x pair[0];} setfirst(q[{-1,-3}]);
bit[4] b; b[{-2,-1}]=measure q[{-1,-3}]; if(b[2]){t q[1];} if(b[-1]){t q[2];}"""
        _, program = compile_clifford_t_source_with_ast(source, optimization_level=0)
        self.assertEqual(collect_dynamic_costs(program)['expected-counts']['t-count'],
                         {'numerator': 1, 'denominator': 1})

    def test_equivalent_negative_and_positive_qubit_arguments_alias(self):
        with self.assertRaisesRegex(SourceCompilationError, 'overlap|disjoint|alias'):
            compile_clifford_t_source_with_ast(HEADER + 'def f(qubit a,qubit b){cx a,b;} f(q[-1],q[3]);')

    def test_indices_outside_both_ends_fail_without_materializing_a_range(self):
        for selector in ('-5', '0:999999999999999999999999999999'):
            raw = openqasm3.parse(HEADER + f'bit b; h q[0]; b=measure q[{selector}]; if(b){{t q[0];}}')
            report = collect_dynamic_costs(raw)
            self.assertIsNone(report['expected-counts']['t-count'])
            self.assertIn('range', report['expected-counts']['reason'])
