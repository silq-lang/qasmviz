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

    def test_classical_result_selects_the_wire_for_a_single_qubit_decomposition(self):
        from qiskit.quantum_info import Operator
        from qiskit import QuantumCircuit
        from qasmviz_qasm3 import needs_source_compilation
        source = HEADER + 'bit b; h q[0]; b=measure q[0]; rx(pi/4) q[int(b)+1];'
        self.assertTrue(needs_source_compilation(openqasm3.parse(source)))
        compiled, _ = compile_clifford_t_source_with_ast(source, optimization_level=0)
        self.assertNotIn('__qasmviz_address', compiled)
        # Substitute each possible outcome and compare the entire isolated
        # post-measurement unitary, including its action on spectator wires.
        for outcome in (0, 1):
            program = openqasm3.parse(compiled)
            program.statements = program.statements[:2] + program.statements[5:]
            for node in program.statements:
                if isinstance(node, openqasm3.ast.QuantumGate):
                    self.assertEqual(len(node.qubits), 1)
                    self.assertIn('int(b)', openqasm3.dumps(node))
                    node.qubits[0].indices = [[openqasm3.ast.IntegerLiteral(outcome + 1)]]
            reference = QuantumCircuit(4)
            reference.rx(3.141592653589793 / 4, outcome + 1)
            self.assertTrue(Operator(convert(program)).equiv(Operator(reference)))

    def test_runtime_selected_wire_can_change_a_later_measurement(self):
        source = HEADER + """bit a; bit b; let pair=q[1:2]; h q[0]; a=measure q[0];
x pair[int(a)]; b=measure q[2]; if(b){t q[3];}"""
        for flag in ('--clifford-t', '--clifford-t-ext'):
            proc = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), flag, '--json'],
                                  input=source, text=True, capture_output=True, check=True)
            expected = json.loads(proc.stdout)['expected-counts']
            self.assertEqual(expected['t-count'], {'numerator': 1, 'denominator': 2})

    def test_runtime_address_requires_a_register_and_a_pure_expression(self):
        for source, reason in (('qubit p; bit b; h p[int(b)];', 'register'),
                               ('bit b; h q[f(b)];', 'side-effect-free'),
                               ('bit b; h q[int(b)+unknown];', 'unknown classical')):
            with self.subTest(source=source), self.assertRaisesRegex(SourceCompilationError, reason):
                compile_clifford_t_source_with_ast(HEADER + source)

    def test_multiple_runtime_operands_keep_their_roles_and_spectators(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        from qasmviz_qasm3 import needs_source_compilation
        ast = openqasm3.ast
        source = ('include "stdgates.inc"; qubit[3] a; qubit[2] b; bit m; '
                  'swap b[int(m)], a[2-int(m)]; ccx a[0], a[-1], b[int(m)];')
        self.assertTrue(needs_source_compilation(openqasm3.parse(source)))
        for level in (0, 3):
            compiled, _ = compile_clifford_t_source_with_ast(source, optimization_level=level)
            for outcome in (0, 1):
                with self.subTest(level=level, outcome=outcome):
                    program = openqasm3.parse(compiled)
                    for stmt in program.statements:
                        if isinstance(stmt, ast.QuantumGate):
                            for wire in stmt.qubits:
                                if 'int(m)' in openqasm3.dumps(wire):
                                    value = outcome if wire.name.name == 'b' else 2 - outcome
                                    wire.indices = [[ast.IntegerLiteral(value)]]
                    reference = QuantumCircuit(5)
                    reference.swap(3 + outcome, 2 - outcome)
                    reference.ccx(0, 2, 3 + outcome)
                    self.assertTrue(Operator(convert(program)).equiv(Operator(reference)))

    def test_addressed_control_changes_feedback_on_the_target(self):
        source = HEADER + """bit b; qubit target; bit out; h q[0]; b=measure q[0];
x q[1]; cx q[int(b)+1], target; out=measure target; if(out){t q[3];}"""
        proc = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), '--clifford-t', '--json'],
                              input=source, text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(proc.stdout)['expected-counts']['t-count'],
                         {'numerator': 1, 'denominator': 2})

    def test_addressed_gate_requires_scalar_disjoint_operands(self):
        for gate, error in (
                ('cx q[int(b)],q[-3];', 'disjoint'),
                ('cx q[int(b)],q[int(b)];', 'disjoint'),
                ('ccx q[0],q[-4],r[int(b)];', 'disjoint'),
                ('cx q,r[int(b)];', 'scalar'),
                ('cx q[4],r[int(b)];', 'range'),
                ('cx r[int(b)],q[f(b)];', 'side-effect-free')):
            with self.subTest(gate=gate), self.assertRaisesRegex(SourceCompilationError, error):
                compile_clifford_t_source_with_ast(HEADER + 'qubit[2] r; bit b; ' + gate)

    def test_runtime_operands_on_disjoint_views_of_one_register(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        ast = openqasm3.ast
        source = (HEADER + 'bit b; let rev=q[-1:-1:0]; let odd=rev[0:2:3]; '
                  'let even=q[{0,2}]; swap even[int(b)],odd[int(b)];')
        compiled, _ = compile_clifford_t_source_with_ast(source)
        for outcome in (0, 1):
            program = openqasm3.parse(compiled)
            for stmt in program.statements:
                if isinstance(stmt, ast.QuantumGate):
                    for wire in stmt.qubits:
                        wire.indices = [[ast.IntegerLiteral(outcome)]]
            prepare_import_indices(program)
            reference = QuantumCircuit(4)
            reference.swap(2*outcome, 3-2*outcome)
            self.assertTrue(Operator(convert(program)).equiv(Operator(reference)))

    def test_runtime_alias_domains_follow_physical_wires(self):
        source = HEADER + 'bit b; let odd=q[1:2:3]; let tail=q[2:3]; '
        compile_clifford_t_source_with_ast(source + 'cx odd[int(b)],q[2];')
        for gate in ('cx odd[int(b)],q[-1];', 'cx odd[int(b)],tail[int(b)];'):
            with self.subTest(gate=gate), self.assertRaisesRegex(SourceCompilationError, 'disjoint'):
                compile_clifford_t_source_with_ast(source + gate)

    def test_complementary_bit_addresses_preserve_control_and_target(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        ast = openqasm3.ast
        source = HEADER + 'bit b; cx q[int(b)],q[1-int(b)]; cx q[int(b)],q[2+int(b)];'
        compiled, _ = compile_clifford_t_source_with_ast(source)
        for b in (0, 1):
            program = openqasm3.parse(compiled)
            for stmt in program.statements:
                if isinstance(stmt, ast.QuantumGate):
                    for wire in stmt.qubits:
                        index = wire.indices[0][0]
                        if isinstance(index, ast.Cast):
                            actual = b
                        else:
                            actual = 1-b if index.op.name == '-' else 2+b
                        wire.indices = [[ast.IntegerLiteral(actual)]]
            reference = QuantumCircuit(4)
            reference.cx(b, 1-b)
            reference.cx(b, 2+b)
            self.assertTrue(Operator(convert(program)).equiv(Operator(reference)))

    def test_bit_address_proof_checks_both_outcomes_and_symbol_bindings(self):
        for statement in ('cx q[int(b)],q[int(a)];', 'cx q[int(b)],q[1];',
                          'if(a){int b=0; cx q[int(b)],q[1-int(b)];}'):
            with self.subTest(statement=statement), self.assertRaisesRegex(SourceCompilationError, 'disjoint'):
                compile_clifford_t_source_with_ast(HEADER + 'bit a; bit b; ' + statement)
