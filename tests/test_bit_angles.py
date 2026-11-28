import math
import subprocess
import sys
import unittest

import numpy as np
import openqasm3
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qasmviz_qasm3 import SourceCompilationError, compile_clifford_t_source_with_ast, needs_source_compilation
from test_constants import emitted_circuit
from test_expected_costs import HEADER, ROOT


class BitAngleTests(unittest.TestCase):
    def test_angle_and_address_use_the_same_measurement(self):
        source = HEADER + 'qubit[2] q; bit b; rx(pi/4 + int(b)*pi/4) q[int(b)];'
        self.assertTrue(needs_source_compilation(openqasm3.parse(source)))
        for level in (0, 3):
            output, _ = compile_clifford_t_source_with_ast(source, optimization_level=level)
            for b in (0, 1):
                expected = QuantumCircuit(2)
                expected.rx((b+1)*math.pi/4, b)
                actual = emitted_circuit(output, otherwise=not b)
                np.testing.assert_allclose(Operator(actual).data, Operator(expected).data, atol=1e-12)

    def test_cli_compiles_the_gate_at_the_live_measurement_site(self):
        import json
        source = HEADER + """qubit[2] q; bit b; h q[0]; b=measure q[0];
p(pi/4*int(b)) q[1]; reset q[0]; b=measure q[0]; p(pi/4*int(b)) q[1];"""
        for flag in ('--clifford-t', '--clifford-t-ext'):
            run = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), flag, '--json'],
                                 input=source, text=True, capture_output=True, check=True)
            result = json.loads(run.stdout)
            self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})

    def test_independent_bit_angles_grow_per_gate_and_shadowing_is_respected(self):
        body = 'qubit q; bit a; bit b; ' + 'p(int(a)*pi/4) q; p(int(b)*pi/4) q;' * 6
        _, program = compile_clifford_t_source_with_ast(HEADER + body, max_loop_variants=1)
        branches = [s for s in program.statements if isinstance(s, openqasm3.ast.BranchingStatement)]
        self.assertEqual(len(branches), 12)
        self.assertTrue(all(not any(isinstance(s, openqasm3.ast.BranchingStatement)
                                    for s in branch.if_block + branch.else_block) for branch in branches))
        for gate in ('p(pi/4*(int(a)+int(b))) q;', 'if(a){int b=3; p(pi/4*int(b)) q;}'):
            with self.assertRaisesRegex(SourceCompilationError, 'classical evaluation'):
                compile_clifford_t_source_with_ast(HEADER + 'qubit q; bit a; bit b; ' + gate)

    def test_original_source_keeps_one_gate_and_prices_its_reached_angle(self):
        from qasmviz_source_costs import original_costs
        source = HEADER + """qubit[2] q; bit b; int n; h q[0]; b=measure q[0];
p(pi/4*int(b)) q[1]; p(pi/4*(1-int(b))) q[1];"""
        program = openqasm3.parse(source)
        before = openqasm3.dumps(program)
        report = original_costs(program)
        self.assertEqual(openqasm3.dumps(program), before)
        self.assertEqual(report['gate-counts']['p'], {'lower': 2, 'upper': 2})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})

    def test_conditional_rotation_state_reaches_a_later_measurement(self):
        from qasmviz_source_costs import original_costs
        src = HEADER + """qubit[2] q; bit b; bit m; int n; h q[0]; b=measure q[0];
rx(pi*int(b)) q[1]; m=measure q[1]; if(m){t q[0];}"""
        report = original_costs(openqasm3.parse(src))
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})

    def test_unreached_noncanonical_angle_does_not_poison_the_mean(self):
        from qasmviz_source_costs import original_costs
        src = HEADER + 'qubit q; int n; bit b; b=measure q; p(pi/7*int(b)) q;'
        result = original_costs(openqasm3.parse(src))
        self.assertIsNone(result['t-count']['upper'])
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 0, 'denominator': 1})

    def test_integer_predicate_selects_an_angle_without_specializing_the_integer(self):
        from qasmviz_source_costs import original_costs
        from qasmviz_dynamic_costs import collect_dynamic_costs
        source = HEADER + """qubit[2] q; bit a; bit b; int[64] i;
h q; a=measure q[0]; b=measure q[1]; i=int(a)+int(b);
p(pi/4*int(i==2 && b)) q[0];"""
        raw = original_costs(openqasm3.parse(source))
        output, compiled = compile_clifford_t_source_with_ast(source, optimization_level=0)
        self.assertEqual(output.count('if ('), 1)
        for report in (raw, collect_dynamic_costs(compiled)):
            self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 4})

    def test_external_word_predicate_needs_two_arms_regardless_of_width(self):
        source = HEADER + 'input uint[64] n; qubit q; rx(pi/4*int(n>200)) q;'
        output, _ = compile_clifford_t_source_with_ast(source, max_loop_variants=1)
        for take in (False, True):
            reference = QuantumCircuit(1)
            reference.rx(math.pi/4 * take, 0)
            actual = emitted_circuit(output, otherwise=not take)
            np.testing.assert_allclose(Operator(actual).data, Operator(reference).data, atol=1e-12)

    def test_extracting_a_predicate_does_not_hide_undefined_names_or_calls(self):
        for predicate in ('n>missing', 'n>f(n)'):
            with self.subTest(predicate=predicate), self.assertRaises(SourceCompilationError):
                compile_clifford_t_source_with_ast(HEADER + 'int n; qubit q; rx(pi*int(' + predicate + ')) q;')
