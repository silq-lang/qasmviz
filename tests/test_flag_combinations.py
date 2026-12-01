"""Targets, output flags and classical control flow in any combination."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import openqasm3
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm2
from qiskit.circuit import IfElseOp
from qiskit.circuit.classical import expr

from qasmviz import format_clbits, run_circuit_and_capture
from qasmviz_import import flatten_scopes
from qasmviz_qasm2 import dumps_qasm2


ROOT = Path(__file__).resolve().parents[1]
HEADER = 'OPENQASM 3.0; include "stdgates.inc"; '
# Every measurement outcome is certain: c == 1, d == 1 and the final state is |001>.
FEEDBACK = HEADER + '''qubit[3] q; bit[2] c; bit d;
x q[0]; c[0] = measure q[0];
for int i in [0:2] { x q[1]; }
if (c == 1) { cx q[1], q[2]; d = measure q[2]; } else { x q[0]; }
if (d) { ccx q[1], q[2], q[0]; ry(pi) q[1]; } else { h q[0]; }
'''
# Needs classical state that Qiskit's importer cannot represent.
CLASSICAL = HEADER + 'qubit q; bit b = 1; while (b) { h q; b = measure q; }'
OPTIONAL = {'--tk2': 'pytket', '--iqm': 'pytket', '--quera-gemini': 'cirq', '--ionq-aria': 'cirq_ionq'}


def cli(*args, source):
    return subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), *args], input=source,
                          capture_output=True, text=True, cwd=ROOT, timeout=120)


def simulate(circuit):
    clbits, state = run_circuit_and_capture(circuit)
    return format_clbits(clbits), [basis for basis, _ in state]


class TargetTests(unittest.TestCase):
    def test_measurement_feedback_runs_on_every_kind_of_target(self):
        for target in ('', '--clifford-t', '--clifford-t-ext', '--clifford-t-ext=[s,sx,cz]',
                       '--cx-u', '--cx-sx', '--ibm-heron-frac', *OPTIONAL):
            if target in OPTIONAL and importlib.util.find_spec(OPTIONAL[target]) is None:
                continue
            with self.subTest(target=target):
                result = cli(*filter(None, [target]), '--run', '--json', source=FEEDBACK)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report['clbits'], '101')
                state = [entry for entry in report['statevector'] if abs(complex(entry['re'], entry['im'])) > 1e-6]
                self.assertEqual([entry['basis'] for entry in state], ['001'])

    def test_all_outputs_together(self):
        for target in ('', '--clifford-t', '--cx-sx'):
            with self.subTest(target=target):
                result = cli(*filter(None, [target]), '--show', '--dump', '--dump2', '--cost', '--run',
                             source=HEADER + 'qubit[2] q; bit b; x q[0]; b = measure q[0]; if (b) { t q[1]; cx q[0], q[1]; }')
                self.assertEqual(result.returncode, 0, result.stderr)
                for text in ('If-0', 'OPENQASM 3', 'OPENQASM 2.0;', 'if (c == 1)', 'measurements: 1',
                             'classical bits: 1', '|11⟩'):
                    self.assertIn(text, result.stdout)

    def test_compiled_feedback_is_drawn_by_default(self):
        result = cli('--clifford-t', source=HEADER + 'qubit q; bit b; h q; b = measure q; if (b) { t q; }')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('If-0', result.stdout)
        self.assertIn('E[t-count]: 0 + 1/2  [0..1]', result.stdout)


class SubroutineTests(unittest.TestCase):
    """Subroutines are expanded on every path; the circuit ends in |11000000000> on every run."""
    SOURCE = (ROOT / 'tests/circuits/mbu-subroutines.qasm').read_text()

    def test_every_path_draws_runs_and_exports(self):
        for target in ('', '--clifford-t', '--clifford-t-ext', '--cx-sx', *OPTIONAL):
            if target in OPTIONAL and importlib.util.find_spec(OPTIONAL[target]) is None:
                continue
            with self.subTest(target=target):
                result = cli(*filter(None, [target]), '--json', '--cost', '--run', '--show', '--dump', '--dump2',
                             source=self.SOURCE)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual((report['width'], report['measurements']), (11, {'lower': 12, 'upper': 12}))
                state = [entry['basis'] for entry in report['run']['statevector']
                         if abs(complex(entry['re'], entry['im'])) > 1e-6]
                self.assertEqual(state, ['11000000000'])
                self.assertIn('If-0', report['diagram'])
                self.assertNotIn('def ', report['qasm3'])
                self.assertEqual(simulate(qasm2.loads(report['qasm2'], strict=True))[1][:1], ['11000000000'])

    def test_default_output_and_depth_do_not_need_a_target(self):
        for target in ([], ['--clifford-t']):
            with self.subTest(target=target):
                result = cli(*target, source=self.SOURCE)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('q_10:', result.stdout)
                self.assertRegex(result.stdout, r'\n +depth: \d+\.\.\d+\n')
                self.assertRegex(result.stdout, r'\n +t-depth: \d+\n')

    def test_inline_limit_applies_without_a_target(self):
        result = cli('--max-inline-statements', '3', source=self.SOURCE)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('max-inline-statements', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def test_return_boundary_only_where_a_subroutine_returns(self):
        plain = cli('--clifford-t', '--dump', source=HEADER + 'def f(qubit a) { bit m; m = measure a; } qubit q; f(q);')
        self.assertNotIn('for ', plain.stdout)
        self.assertNotIn('bool', plain.stdout)
        early = cli('--clifford-t', '--dump', source=HEADER +
                    'def f(qubit a) -> bit { bit m; m = measure a; if (m) { return m; } x a; return m; } '
                    'qubit q; bit r; r = f(q);')
        self.assertEqual(early.returncode, 0, early.stderr)
        self.assertIn('break;', early.stdout)


class ScopeLoweringTests(unittest.TestCase):
    def lower(self, body):
        program = openqasm3.parse(HEADER + body)
        changed = flatten_scopes(program)
        return changed, ' '.join(openqasm3.dumps(program).split()).split('include "stdgates.inc"; ')[1]

    def test_scopes_are_spliced_and_bits_become_global(self):
        self.assertEqual(self.lower('qubit q; { bit m; m = measure q; if (m) { { bit n; n = measure q; } } }'),
                         (True, 'qubit q; bit m; m = measure q; bit n; if (m) { n = measure q; }'))

    def test_bindings_that_could_change_meaning_stay(self):
        for body in ('qubit[1] q; bit m; { bit m; m = measure q; }',
                     'qubit[1] q; bit c; if (c) { bit m = 1; }',
                     'qubit[1] q; bit c; if (c) { int n; }'):
            with self.subTest(body=body):
                self.assertEqual(self.lower(body), (False, body))

    def test_ordinary_programs_are_untouched(self):
        self.assertFalse(self.lower('qubit[2] q; bit[2] c; c = measure q; if (c[0]) { x q[1]; }')[0])


class JsonTests(unittest.TestCase):
    SOURCE = HEADER + 'qubit[2] q; bit b; x q[0]; b = measure q[0]; if (b) { x q[1]; }'

    def test_json_carries_every_requested_output(self):
        for target in ([], ['--clifford-t']):
            with self.subTest(target=target):
                result = cli(*target, '--json', '--cost', '--run', '--dump', '--dump2', '--show', source=self.SOURCE)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report['width'], 2)
                self.assertEqual(report['run']['clbits'], '1')
                self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['11'])
                self.assertIn('OPENQASM 3', report['qasm3'])
                self.assertTrue(report['qasm2'].startswith('OPENQASM 2.0;'))
                self.assertIn('If-0', report['diagram'])

    def test_single_outputs_keep_their_shape(self):
        run = json.loads(cli('--json', '--run', source=self.SOURCE).stdout)
        self.assertEqual(set(run), {'clbits', 'statevector'})
        dump = json.loads(cli('--json', '--dump', source=self.SOURCE).stdout)
        self.assertEqual(set(dump), {'qasm3'})
        self.assertIn('gate-count', json.loads(cli('--json', source=self.SOURCE).stdout))


class UnavailableCircuitTests(unittest.TestCase):
    def test_costs_and_text_do_not_need_a_circuit(self):
        for target in ([], ['--clifford-t']):
            with self.subTest(target=target):
                result = cli(*target, source=CLASSICAL)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('measurements: ≥ 0', result.stdout)
                result = cli(*target, '--dump', source=CLASSICAL)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('while (b)', result.stdout)

    def test_circuit_outputs_fail_with_one_line(self):
        for target in ([], ['--clifford-t'], ['--cx-sx']):
            for option in ('--run', '--show', '--dump2'):
                with self.subTest(target=target, option=option):
                    result = cli(*target, option, source=CLASSICAL)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, '')
                    self.assertIn('initialisation of classical bits is not supported', result.stderr)
                    self.assertEqual(len(result.stderr.splitlines()), 1)


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.q, self.c, self.d = QuantumRegister(3, 'q'), ClassicalRegister(2, 'c'), ClassicalRegister(1, 'd')
        self.circuit = QuantumCircuit(self.q, self.c, self.d)

    def test_switch_selects_one_case(self):
        qc = self.circuit
        qc.x(0)
        qc.measure(0, self.c[1])
        with qc.switch(self.c) as case:
            with case(0):
                qc.x(1)
            with case(1, 2):
                qc.x(2)
            with case(case.DEFAULT):
                qc.h(1)
        self.assertEqual(simulate(qc), ('010', ['101']))

    def test_expression_conditions_and_else(self):
        qc = self.circuit
        qc.x(1)
        qc.measure(1, self.c[0])
        qc.measure(0, self.c[1])
        with qc.if_test(expr.logic_and(self.c[0], expr.logic_not(self.c[1]))) as otherwise:
            qc.x(2)
        with otherwise:
            qc.x(0)
        with qc.if_test(expr.equal(self.c, 1)):
            qc.measure(2, self.d[0])
        self.assertEqual(simulate(qc), ('101', ['011']))

    def test_break_and_continue(self):
        qc = self.circuit
        with qc.for_loop(range(5)):
            qc.x(0)
            qc.measure(0, self.c[0])
            with qc.if_test((self.c[0], 0)):
                qc.continue_loop()
            qc.x(1)
            qc.measure(1, self.d[0])
            with qc.if_test((self.d[0], 0)):
                qc.break_loop()
        self.assertEqual(simulate(qc), ('100', ['100']))

    def test_while_loop_and_loop_index_angle(self):
        qc = self.circuit
        qc.x(0)
        qc.measure(0, self.d[0])
        with qc.while_loop((self.d, 1)):
            qc.x(2)
            qc.x(0)
            qc.measure(0, self.d[0])
        with qc.for_loop(range(1, 3)) as index:
            qc.rx(index * 3.141592653589793, 1)
        self.assertEqual(simulate(qc), ('000', ['011']))

    def test_block_with_its_own_permuted_bits(self):
        qc = self.circuit
        body = QuantumCircuit(2, 1)
        body.x(1)
        body.measure(1, 0)
        qc.x(2)
        qc.measure(2, self.c[1])
        qc.append(IfElseOp((qc.clbits[1], 1), body), [self.q[2], self.q[0]], [self.d[0]])
        self.assertEqual(simulate(qc), ('011', ['101']))

    def test_bits_are_reported_in_declaration_order(self):
        qc = QuantumCircuit(QuantumRegister(12, 'q'), ClassicalRegister(1, 'z'), ClassicalRegister(11, 'a'))
        qc.x(0)
        qc.measure(0, 0)
        qc.x(2)
        qc.measure(2, 3)
        self.assertEqual(simulate(qc)[0], '100100000000')


class Qasm2ControlFlowTests(unittest.TestCase):
    def test_single_bit_tests_and_bounded_loops(self):
        result = cli('--dump2', source=HEADER + '''qubit[3] q; bit[2] c; bit d;
x q[0]; c[0] = measure q[0];
for int i in [0:2] { x q[1]; rx(pi*i) q[2]; }
if (c == 1) { cx q[1], q[2]; rz(0.3) q[2]; }
d = measure q[2];
if (d) { x q[0]; }''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('x q[1];'), 3)
        self.assertIn('if (c_1 == 1) x q[0];', result.stdout)
        self.assertEqual(simulate(qasm2.loads(result.stdout, strict=True)), ('100', ['110']))

    def test_inexpressible_control_flow_is_reported(self):
        circuit = QuantumCircuit(1, 2)
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.x(0)
        with self.assertRaisesRegex(qasm2.QASM2ExportError, 'one bit of a larger register'):
            dumps_qasm2(circuit)
        result = cli('--dump2', source=HEADER + 'qubit q; bit b; b = measure q; while (b) { x q; b = measure q; }')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--dump2 unavailable: OpenQASM 2 does not support control-flow constructs', result.stderr)
        self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
    unittest.main()
