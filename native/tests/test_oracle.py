"""Check native output against the existing Python conformance oracle."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

BINARY = str(Path(sys.argv.pop(1)).resolve())
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))

import numpy as np
from qiskit.quantum_info import Operator
from qiskit_qasm3_import import parse

from run_port_corpus import MANIFEST, run_case


class OracleTests(unittest.TestCase):
    def test_text_diagrams_match_python(self):
        header = 'OPENQASM 3.0; include "stdgates.inc"; '
        cases = (
            ('qubit[3] r; bit[2] c; h r[0]; x r[1]; cx r[0],r[2]; c[1]=measure r[2]; reset r[1];', -1),
            ('qubit[2] q; h q[0]; s q[0]; h q[1]; x q[0]; cx q[0],q[1]; t q[1];', 18),
            ('qubit[4] q; bit[3] c; reset q[0]; c[1]=measure q[2]; p(pi/4) q[0]; '
             'h q[3]; h q[1]; y q[3]; c[0]=measure q[0];', -1),
            ('qubit[3] q; bit[2] c; h q[0]; c[1]=measure q[0]; '
             'if(c[1]) { x q[1]; } else { h q[2]; } t q[1];', -1),
            ('qubit[3] q; for int i in [0:2] { x q[0]; cx q[0],q[1]; } h q[2];', -1),
            ('qubit[2] q; for int i in {1,3,7,9,11} { h q[0]; }', -1),
            ('qubit[3] q; gphase(pi/4); cp(pi/2) q[0],q[2]; cry(pi/2) q[2],q[0]; barrier q;', -1),
            ('qubit[1] data; p(pi/32) data[0]; rz(10*pi) data[0];', -1),
        )
        for body, fold in cases:
            with self.subTest(body=body, fold=fold):
                source = header + body
                expected = str(parse(source).draw(fold=fold)).replace('|0>', '|0⟩')
                result = subprocess.run([BINARY, '--show', '--no-cost', f'--fold={fold}', '--json'],
                                        input=source, text=True, capture_output=True, check=True)
                self.assertEqual(json.loads(result.stdout)['diagram'], expected)

    def test_simulation_format_matches_python(self):
        from importlib.util import find_spec
        if find_spec('qblaze') is None:
            self.skipTest('Python qblaze is not installed')
        python = [sys.executable, str(Path(__file__).resolve().parents[2] / 'qasmviz.py')]
        header = 'OPENQASM 3.0; include "stdgates.inc"; '
        cases = (
            ('qubit[2] q; h q; t q[0]; z q[1];', []),
            ('qubit[2] q; h q; s q[0]; tdg q[1];', []),
            ('qubit[4] q; h q;', []),
            ('qubit[3] q; bit[3] c; x q[0]; c=measure q;', []),
            ('qubit[3] q; bit[3] c; x q[0]; c=measure q;', ['--json']),
        )
        for body, flags in cases:
            def run(cmd):
                return subprocess.check_output([*cmd, '--run', *flags], input=header + body, text=True)
            expected = run(python)
            for backend in ([], ['--no-qblaze']):
                with self.subTest(body=body, flags=flags, backend=backend):
                    self.assertEqual(run([BINARY, *backend]), expected)

    def test_dense_simulation_preserves_controls_wire_order_and_phase(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector

        source = '''OPENQASM 3.0; include "stdgates.inc";
qubit[11] q; h q; ry(0.31) q[8]; cx q[9], q[2];
iswap q[10], q[1]; negctrl @ gphase(pi/7) q[5];
rxx(pi/6) q[7], q[3]; cp(pi/5) q[5], q[4];
h q[3]; sx q[2]; gphase(pi/11);
'''
        result = subprocess.run([BINARY, '--run', '--json'], input=source, text=True,
                                capture_output=True, check=True)
        native = np.zeros(1 << 11, dtype=complex)
        for entry in json.loads(result.stdout)['statevector']:
            native[int(entry['basis'][::-1], 2)] = complex(entry['re'], entry['im'])

        reference = QuantumCircuit(11)
        reference.h(range(11))
        reference.ry(0.31, 8)
        reference.cx(9, 2)
        reference.iswap(10, 1)
        reference.x(5)
        reference.p(np.pi / 7, 5)
        reference.x(5)
        reference.rxx(np.pi / 6, 7, 3)
        reference.cp(np.pi / 5, 5, 4)
        reference.h(3)
        reference.sx(2)
        reference.global_phase = np.pi / 11
        np.testing.assert_allclose(native, Statevector.from_instruction(reference).data, atol=2e-13, rtol=0)

    def test_supported_shared_conformance_cases(self):
        names = {
            'logical-output-wires', 'negative-controlled-phase', 'conditional-execution-bounds',
            'classical-integer-dataflow', 'logical-integer-feedback', 'inlined-measurements-in-loop',
            'custom-clifford-basis', 'incomplete-clifford-basis', 'expected-uncomputation-cost',
            'expected-correlated-measurements', 'measurement-selected-rotation-and-wires',
            'independent-competing-t-layers', 'geometric-retry', 'strict-qasm2-phases', 'expected-ripple-adder',
        }
        self.assertTrue(names <= {case['name'] for case in MANIFEST['cases']})
        for case in MANIFEST['cases']:
            if case['name'] in names:
                with self.subTest(case=case['name']):
                    run_case(case, [BINARY])

    def test_approximate_rotation_error_bounds_include_global_phase(self):
        help_text = subprocess.check_output([BINARY, '--help'], text=True)
        if 'Approximate synthesis: available' not in help_text:
            self.skipTest('Approximate synthesis is disabled')
        case, = [case for case in MANIFEST['cases'] if case['name'] == 'per-rotation-approximation-budget']
        run_case(case, [BINARY])
        from qiskit import QuantumCircuit
        for eps in (1e-5, 1e-10):
            for gate, angle in [('rz', -0.715), ('rz', 1e-14), ('rx', np.pi/7), ('ry', np.pi/16), ('p', 0.31337)]:
                with self.subTest(eps=eps, gate=gate):
                    source = ('OPENQASM 3.0; include "stdgates.inc"; qubit q; '
                              f'const float[64] theta = {angle}; {gate}(theta) q;')
                    outcome = subprocess.run([BINARY, '--clifford-t', '--dump', '--eps', str(eps)],
                                             input=source, text=True, capture_output=True, check=True)
                    reference = QuantumCircuit(1)
                    getattr(reference, gate)(angle, 0)
                    error = np.linalg.norm(Operator(parse(outcome.stdout.replace(f"const float[64] theta = {angle};", ""))).data - Operator(reference).data, 2)
                    self.assertLessEqual(error, eps)

    def test_sqrt_t_unitaries_include_global_phase(self):
        header = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; '
        exact = header + ('ry(3*pi/8) q[0]; ctrl @ t q[0], q[1]; '
                          'rz(-15*pi/8) q[1]; U(pi/8,pi/4,-pi/8) q[0];')
        # The importer uses the legacy U convention. Native OpenQASM 3
        # includes an additional exp(i theta/2) factor.
        expected = np.exp(1j * np.pi / 16) * Operator(parse(exact)).data
        for flag in ['--clifford-st', '--clifford-st-ext=[s,sx,ecr]']:
            actual = subprocess.check_output([BINARY, flag, '--dump'], input=exact, text=True)
            np.testing.assert_allclose(Operator(parse(actual)).data, expected,
                                       atol=2e-13, rtol=0)

    def test_joint_cyclosynth_operator_error(self):
        if 'Cyclosynth: available' not in subprocess.check_output([BINARY, '--help'], text=True):
            self.skipTest('cyclosynth is disabled')
        source = 'OPENQASM 3.0; include "stdgates.inc"; qubit q; U(0.82,-0.4,0.315) q;'
        for flag in ['--clifford-t-ext', '--clifford-st-ext']:
            backend = ['--use-cyclosynth'] if flag == '--clifford-t-ext' else []
            actual = subprocess.check_output([BINARY, flag, *backend, '--eps=1e-4', '--dump'], input=source, text=True)
            expected = np.exp(0.41j) * Operator(parse(source)).data
            error = np.linalg.norm(Operator(parse(actual)).data - expected, 2)
            self.assertLessEqual(error, 1e-4)

    def test_gate_definition_substitutes_parameters_and_wire_order(self):
        source = ('OPENQASM 3.0; include "stdgates.inc"; '
                  'gate own(a) c,t { p(a) t; cx c,t; gphase(-pi/4); } '
                  'qubit[3] q; own(pi/4) q[2],q[0];')
        output = subprocess.run([BINARY, '--clifford-t', '--dump'], input=source,
                                text=True, capture_output=True, check=True).stdout
        np.testing.assert_allclose(Operator(parse(output)).data, Operator(parse(source)).data, atol=1e-12)

    def test_custom_gate_broadcast_resolves_slices_lane_by_lane(self):
        source = ('OPENQASM 3.0; include "stdgates.inc"; '
                  'gate pair(a) first, second { p(a) second; cx first,second; } '
                  'qubit[4] q; inv @ pair(pi/4) q[{2,0}],q[1:2:3];')
        output = subprocess.run([BINARY, '--clifford-t', '--dump'], input=source,
                                text=True, capture_output=True, check=True).stdout
        np.testing.assert_allclose(Operator(parse(output)).data, Operator(parse(source)).data, atol=1e-12)

    def test_named_clifford_exports_have_portable_exact_definitions(self):
        from qiskit import QuantumCircuit
        for name in ('sxdg', 'iswap', 'ecr', 'dcx'):
            with self.subTest(name=name):
                width = 1 if name == 'sxdg' else 2
                operands = 'q[0]' if width == 1 else 'q[1],q[0]'
                source = f'include "stdgates.inc"; qubit[{width}] q; {name} {operands};'
                for target in ('--clifford-t-ext', '--clifford-t-ext=[s,sx,ecr]'):
                    result = subprocess.run([BINARY, target, '--dump'], input=source, text=True,
                                            capture_output=True, check=True)
                    reference = QuantumCircuit(width)
                    getattr(reference, name)(*reversed(range(width)))
                    np.testing.assert_allclose(Operator(parse(result.stdout)).data, Operator(reference).data,
                                               atol=1e-12, rtol=0)

    def test_gate_modifiers_preserve_unitaries_of_definitions_and_global_phase(self):
        circuits = [
            'inv @ own(pi/2) q[0],q[1];',
            'pow(2) @ own(pi/4) q[1],q[0];',
            'negctrl @ inv @ own(pi/2) q[2],q[0],q[1];',
            'negctrl @ ctrl @ x q[2],q[1],q[0];',
            'ctrl(2) @ gphase(pi/2) q[1],q[2];',
            'ctrl(2) @ p(pi) q[0],q[1],q[2];',
            'ctrl @ U(pi/2, pi, -pi/2) q[0],q[2];',
            'ctrl @ ry(pi/2) q[2],q[1];',
            'ctrl @ swap q[0],q[1],q[2];',
        ]
        header = ('OPENQASM 3.0; include "stdgates.inc"; '
                  'gate own(a) b,c { p(a) c; h b; gphase(a/2); } qubit[3] q; ')
        for circuit in circuits:
            with self.subTest(circuit=circuit):
                source = header + circuit
                out = subprocess.run([BINARY, '--legacy-u', '--clifford-t', '--dump'], input=source, text=True,
                                     capture_output=True, check=True).stdout
                np.testing.assert_allclose(Operator(parse(out)).data, Operator(parse(source)).data,
                                           atol=1e-12, rtol=0)

    def test_phase_merging_preserves_the_scalar_phase_of_rotations(self):
        source = ('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; '
                  'rz(pi/2) q[0]; t q[1]; rz(pi/2) q[0]; t q[1]; '
                  'cx q[0],q[1]; y q[1]; y q[1];')
        out = subprocess.run([BINARY, '--clifford-t', '--opt=3', '--dump'], input=source,
                             text=True, capture_output=True, check=True).stdout
        self.assertNotIn('t q[1]', out)
        np.testing.assert_allclose(Operator(parse(out)).data, Operator(parse(source)).data, atol=1e-12, rtol=0)

    def test_real_gate_powers_use_the_principal_phase_in_modifier_order(self):
        from qiskit.circuit.library import ECRGate, RXGate, SGate, SwapGate, SXGate, XGate

        swap = Operator(SwapGate()).data
        square_root_swap = (np.eye(4) + swap + 1j * (np.eye(4) - swap)) / 2
        root_iswap = np.eye(4, dtype=complex)
        root_iswap[1:3, 1:3] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
        root_ecr = ((1+1j) * np.eye(4) + (1-1j) * Operator(ECRGate()).data) / 2
        cases = (
            (1, 'pow(0.5) @ inv @ x q[0];', Operator(SXGate()).data),
            (1, 'inv @ pow(0.5) @ x q[0];', Operator(SXGate().inverse()).data),
            (1, 'pow(0.5) @ pow(2) @ x q[0];', np.eye(2)),
            (1, 'pow(2) @ pow(0.5) @ x q[0];', Operator(XGate()).data),
            (1, 'pow(0.5) @ rx(3*pi) q[0];', Operator(RXGate(-np.pi/2)).data),
            (1, 'pow(0.5) @ rz(2*pi) q[0];', 1j * np.eye(2)),
            (2, 'negctrl @ pow(0.5) @ z q[0],q[1];', Operator(SGate().control(ctrl_state=0)).data),
            (2, 'pow(0.5) @ swap q[0],q[1];', square_root_swap),
            (2, 'pow(0.5) @ iswap q[0],q[1];', root_iswap),
            (2, 'pow(0.5) @ ecr q[0],q[1];', root_ecr),
            (2, 'pow(0.5) @ cu(0,0,pi,pi) q[0],q[1];', np.diag([1, 1j, 1, 1])),
            (2, 'pow(0.5) @ cu3(0,0,pi) q[0],q[1];', Operator(SGate().control()).data),
        )
        for width, operation, expected in cases:
            with self.subTest(operation=operation):
                source = f'OPENQASM 3.0; include "stdgates.inc"; qubit[{width}] q; {operation}'
                out = subprocess.run([BINARY, '--clifford-t', '--dump'], input=source, text=True,
                                     capture_output=True, check=True).stdout
                np.testing.assert_allclose(Operator(parse(out)).data, expected, atol=1e-12, rtol=0)

    def test_fractional_euler_powers_retain_matrix_and_controlled_phase(self):
        import json
        from qiskit import qasm2
        from qiskit.circuit.library import UGate, UnitaryGate

        base = np.exp(1.2j) * Operator(UGate(2.4, -0.2, 1.1)).data
        phases, vectors = np.linalg.eig(base)
        root = vectors @ np.diag(np.exp(-0.37j * np.angle(phases))) @ np.linalg.inv(vectors)
        expected = Operator(UnitaryGate(root).control(ctrl_state=0)).data
        header = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; '
        source = header + 'negctrl @ inv @ pow(0.37) @ U(2.4,-0.2,1.1) q[0],q[1];'
        for flags in ([], ['--cx-rx']):
            report = json.loads(subprocess.check_output([BINARY, *flags, '--dump', '--dump2', '--run', '--json'],
                                                        input=source, text=True))
            np.testing.assert_allclose(Operator(qasm2.loads(report['qasm2'], strict=True)).data,
                                       expected, atol=1e-12, rtol=0)
            if flags:
                np.testing.assert_allclose(Operator(parse(report['qasm3'])).data, expected, atol=1e-12, rtol=0)
            actual = np.zeros(4, dtype=complex)
            for entry in report['run']['statevector']:
                actual[int(entry['basis'][::-1], 2)] = complex(entry['re'], entry['im'])
            np.testing.assert_allclose(actual, expected[:, 0], atol=1e-12, rtol=0)

        for modifier, phase in (('pow(0.5) @ inv @', 1j), ('inv @ pow(0.5) @', -1j)):
            source = header + f'ctrl @ {modifier} u3(2*pi,0,0) q[0],q[1];'
            compiled = subprocess.check_output([BINARY, '--clifford-t', '--dump'], input=source, text=True)
            np.testing.assert_allclose(Operator(parse(compiled)).data, np.diag([1, phase, 1, phase]), atol=1e-12)

    def test_user_defined_gate_roots_retain_relative_phase_in_export(self):
        import json
        from qiskit import QuantumCircuit, qasm2
        from qiskit.circuit.library import UnitaryGate

        reference = QuantumCircuit(1)
        reference.h(0)
        reference.p(0.77, 0)
        reference.h(0)
        reference.global_phase = 0.14
        expected = Operator(UnitaryGate(Operator(reference).data).control(ctrl_state=0)).data
        source = ('OPENQASM 3.0; include "stdgates.inc"; const float before = 0.2; '
                  'gate own(theta) wire { h wire; p(theta) wire; h wire; gphase(before); } '
                  'qubit[2] q; negctrl @ pow(0.7) @ own(1.1) q[0],q[1];')
        report = json.loads(subprocess.check_output([BINARY, '--cz-rx', '--dump', '--dump2', '--json'],
                                                    input=source, text=True))
        source3 = report['qasm3'].replace('const float before = 0.2;', '')
        np.testing.assert_allclose(Operator(parse(source3)).data, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(Operator(qasm2.loads(report['qasm2'], strict=True)).data,
                                   expected, atol=1e-12, rtol=0)
        if 'Approximate synthesis: available' in subprocess.check_output([BINARY, '--help'], text=True):
            approx = subprocess.check_output([BINARY, '--clifford-t', '--eps=1e-5', '--dump'], input=source, text=True)
            matrix = Operator(parse(approx.replace('const float before = 0.2;', ''))).data
            self.assertLessEqual(np.linalg.norm(matrix - expected, 2), 1e-4)

    def test_fractional_gates_with_multiple_controls_preserve_every_branch(self):
        from qiskit.circuit.library import UGate, UnitaryGate

        base = np.exp(0.55j) * Operator(UGate(1.1, 0.2, -0.5)).data
        phases, vectors = np.linalg.eig(base)
        powered = vectors @ np.diag(np.exp(0.43j * np.angle(phases))) @ np.linalg.inv(vectors)
        header = 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; '
        for operation, expected in (
            ('negctrl @ ctrl @ pow(0.43) @ U(1.1,0.2,-0.5) q[0],q[1],q[2];',
             Operator(UnitaryGate(powered).control(2, ctrl_state=2)).data),
            ('ctrl @ pow(0.5) @ cu(0,0,pi,pi) q[0],q[1],q[2];', np.diag([1, 1, 1, 1j, 1, 1, 1, 1])),
        ):
            for extra in ([], ['--width=4']):
                with self.subTest(operation=operation, flags=extra):
                    result = subprocess.check_output([BINARY, '--cx-rx', '--dump', *extra],
                                                     input=header+operation, text=True)
                    matrix = Operator(parse(result)).data
                    np.testing.assert_allclose(matrix[:8, :8], expected, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(matrix[8:, :8], 0, atol=1e-12, rtol=0)

    def test_single_added_control_on_multiqubit_gates_rebases_and_exports(self):
        import json
        from qiskit import qasm2
        from qiskit.circuit.library import (
            CCXGate, CHGate, CPhaseGate, CRXGate, CSwapGate, CUGate, DCXGate, ECRGate, RYYGate, iSwapGate,
        )

        gates = [('ccx', CCXGate()), ('ch', CHGate()), ('cp(0.7)', CPhaseGate(0.7)),
                 ('crx(0.3)', CRXGate(0.3)), ('cswap', CSwapGate()),
                 ('cu(0.6,0.4,-0.1,0.2)', CUGate(0.6, 0.4, -0.1, 0.2)),
                 ('dcx', DCXGate()), ('ecr', ECRGate()), ('iswap', iSwapGate()), ('ryy(0.9)', RYYGate(0.9))]
        for index, (instruction, gate) in enumerate(gates):
            with self.subTest(instruction=instruction):
                open_control = index % 2 == 0
                width = gate.num_qubits + 1
                wires = ','.join(f'q[{i}]' for i in range(width))
                modifier = 'negctrl' if open_control else 'ctrl'
                source = (f'include "stdgates.inc"; qubit[{width}] q; '
                          f'{modifier} @ {instruction} {wires};')
                expected = Operator(gate.control(ctrl_state=int(not open_control), annotated=False)).data
                for flags in ([], ['--cx-rx']):
                    report = json.loads(subprocess.check_output([BINARY, *flags, '--dump', '--dump2', '--json'],
                                                                input=source, text=True))
                    np.testing.assert_allclose(Operator(parse(report['qasm3'])).data, expected, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(Operator(qasm2.loads(report['qasm2'], strict=True)).data,
                                               expected, atol=1e-12, rtol=0)

    def test_controlled_multiqubit_broadcast_preserves_lane_order_with_shared_wires(self):
        from qiskit import QuantumCircuit

        expected = QuantumCircuit(5)
        for target in (4, 3, 2):
            expected.cswap(0, 1, target)
        source = 'include "stdgates.inc"; qubit[5] q; ctrl @ swap q[0],q[1],q[4:-1:2];'
        compiled = subprocess.check_output([BINARY, '--cx-u', '--dump'], input=source, text=True)
        np.testing.assert_allclose(Operator(parse(compiled)).data, Operator(expected).data, atol=1e-12, rtol=0)

    def test_hardware_optimization_fuses_single_qubit_sequences_with_their_phase(self):
        import json
        from qiskit import QuantumCircuit

        source = 'include "stdgates.inc"; qubit q; rz(-0.33) q; h q; ry(0.17) q; t q;'
        reference = QuantumCircuit(1)
        reference.rz(-0.33, 0)
        reference.h(0)
        reference.ry(0.17, 0)
        reference.t(0)
        for level, count in ((0, 4), (3, 1)):
            result = json.loads(subprocess.check_output(
                [BINARY, '--cx-u', f'--opt={level}', '--dump', '--cost', '--json'],
                input=source, text=True))
            self.assertEqual(result['gate-count'], {'lower': count, 'upper': count})
            np.testing.assert_allclose(Operator(parse(result['qasm3'])).data,
                                       Operator(reference).data, atol=1e-12, rtol=0)

        source = 'qubit q; U(0.4,0.5,0.6) q; U(0.7,-0.8,0.9) q;'
        reference = QuantumCircuit(1)
        reference.u(0.4, 0.5, 0.6, 0)
        reference.u(0.7, -0.8, 0.9, 0)
        reference.global_phase = (0.4 + 0.7) / 2
        result = json.loads(subprocess.check_output(
            [BINARY, '--cx-u', '--opt=3', '--dump', '--cost', '--json'], input=source, text=True))
        self.assertEqual(result['gate-count'], {'lower': 1, 'upper': 1})
        np.testing.assert_allclose(Operator(parse(result['qasm3'])).data,
                                   Operator(reference).data, atol=1e-12, rtol=0)

    def test_fractional_custom_gate_powers_compose_bounded_loops_in_order(self):
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(1)
        for turns in (1, 2):
            circuit.p(0.37 * turns, 0)
            circuit.h(0)
        phases, vectors = np.linalg.eig(Operator(circuit).data)
        expected = vectors @ np.diag(np.exp(0.5j * np.angle(phases))) @ np.linalg.inv(vectors)
        source = ('OPENQASM 3.0; include "stdgates.inc"; '
                  'gate own(theta) w { for int i in [1:2] { p(i*theta) w; h w; } } '
                  'qubit q; pow(0.5) @ own(0.37) q;')
        result = subprocess.check_output([BINARY, '--cx-u', '--dump'], input=source, text=True)
        np.testing.assert_allclose(Operator(parse(result)).data, expected, atol=1e-12, rtol=0)
        oversize = source.replace('[1:2]', '[1:10000]')
        outcome = subprocess.run([BINARY, '--cx-u', '--max-inline-statements=20', '--dump'],
                                 input=oversize, text=True, capture_output=True)
        self.assertNotEqual(outcome.returncode, 0)
        self.assertIn('finite iterations within --max-inline-statements', outcome.stderr)

    def test_fractional_two_qubit_definitions_preserve_spectrum_and_wire_order(self):
        import json
        from qiskit import QuantumCircuit, qasm2
        from qiskit.circuit.library import UnitaryGate

        base = QuantumCircuit(2)
        base.h(0)
        base.cx(1, 0)
        base.rx(0.341, 1)
        base.cp(0.287, 0, 1)
        base.global_phase = 0.193
        phases, vectors = np.linalg.eig(Operator(base).data)
        powered = vectors @ np.diag(np.exp(0.63j * np.angle(phases))) @ np.linalg.inv(vectors)
        reference = QuantumCircuit(3)
        reference.append(UnitaryGate(powered).control(ctrl_state=0), [1, 2, 0])
        expected = Operator(reference).data
        header = ('OPENQASM 3.0; include "stdgates.inc"; '
                  'gate pair(a) x_, y_ { h x_; cx y_, x_; rx(a) y_; '
                  'cp(0.287) x_, y_; gphase(0.193); } qubit[3] q; ')
        operation = 'negctrl @ pow(0.63) @ pair(0.341) q[1],q[2],q[0];'
        for target in ([], ['--cx-u'], ['--ecr-sx']):
            with self.subTest(target=target):
                report = json.loads(subprocess.check_output([BINARY, *target, '--dump', '--dump2', '--json'],
                                                            input=header + operation, text=True))
                np.testing.assert_allclose(Operator(qasm2.loads(report['qasm2'], strict=True)).data,
                                           expected, atol=1e-12, rtol=0)
                if target:
                    np.testing.assert_allclose(Operator(parse(report['qasm3'])).data,
                                               expected, atol=1e-12, rtol=0)
        for column in range(8):
            with self.subTest(column=column):
                prep = ''.join(f'x q[{i}];' for i in range(3) if column & (1 << i))
                source = header + prep + operation
                report = json.loads(subprocess.check_output([BINARY, '--run', '--json'], input=source, text=True))
                actual = np.zeros(8, dtype=complex)
                for entry in report['statevector']:
                    actual[int(entry['basis'][::-1], 2)] = complex(entry['re'], entry['im'])
                np.testing.assert_allclose(actual, expected[:, column], atol=1e-12, rtol=0)

    def test_fractional_two_qubit_target_approximation_preserves_phase(self):
        if 'Approximate synthesis: available' not in subprocess.check_output([BINARY, '--help'], text=True):
            self.skipTest('Approximate synthesis is disabled')
        from qiskit import QuantumCircuit

        base = QuantumCircuit(2)
        base.h(0)
        base.cx(0, 1)
        base.p(0.42, 0)
        base.h(1)
        values, basis = np.linalg.eig(Operator(base).data)
        expected = basis @ np.diag(np.exp(-0.7j * np.angle(values))) @ np.linalg.inv(basis)
        source = ('include "stdgates.inc"; gate own a,b { h a; cx a,b; p(0.42) a; h b; } '
                  'qubit[2] q; inv @ pow(0.7) @ own q[0],q[1];')
        compiled = subprocess.check_output([BINARY, '--clifford-t', '--eps=1e-7', '--dump'],
                                           input=source, text=True)
        self.assertLessEqual(np.linalg.norm(Operator(parse(compiled)).data - expected, 2), 6e-6)

    def test_dcx_fractional_power_uses_the_principal_spectrum_with_an_added_control(self):
        from qiskit import QuantumCircuit, qasm2
        from qiskit.circuit.library import DCXGate, UnitaryGate

        eig, basis = np.linalg.eig(Operator(DCXGate()).data)
        power = basis @ np.diag(np.exp(0.61j * np.angle(eig))) @ np.linalg.inv(basis)
        expected = QuantumCircuit(3)
        expected.append(UnitaryGate(power).control(ctrl_state=0), [2, 1, 0])
        source = ('include "stdgates.inc"; qubit[3] q; '
                  'negctrl @ inv @ pow(-0.61) @ dcx q[2],q[1],q[0];')
        output = subprocess.check_output([BINARY, '--cx-rx', '--dump'], input=source, text=True)
        np.testing.assert_allclose(Operator(parse(output)).data, Operator(expected).data, atol=1e-12, rtol=0)
        output2 = subprocess.check_output([BINARY, '--dump2'], input=source, text=True)
        np.testing.assert_allclose(Operator(qasm2.loads(output2, strict=True)).data,
                                   Operator(expected).data, atol=1e-12, rtol=0)

    def test_fractional_three_qubit_definition_broadcasts_the_same_matrix_per_lane(self):
        import json
        from qiskit import QuantumCircuit, qasm2
        from qiskit.circuit.library import UnitaryGate

        gate = QuantumCircuit(3)
        gate.h(0)
        gate.cp(0.19, 1, 2)
        gate.ccx(2, 0, 1)
        gate.ry(-0.27, 2)
        gate.global_phase = 0.137
        values, basis = np.linalg.eig(Operator(gate).data)
        power = basis @ np.diag(np.exp(0.8j * np.angle(values))) @ np.linalg.inv(basis)
        reference = QuantumCircuit(6)
        for wire_set in ([2, 0, 1], [5, 3, 4]):
            reference.append(UnitaryGate(power), wire_set)
        source = ('include "stdgates.inc"; '
                  'gate step a,b,c { h a; cp(0.19) b,c; ccx c,a,b; ry(-0.27) c; gphase(0.137); } '
                  'qubit[6] q; pow(0.8) @ step q[{2,5}],q[{0,3}],q[{1,4}];')
        report = json.loads(subprocess.check_output([BINARY, '--cx-u', '--dump', '--dump2', '--run', '--json'],
                                                    input=source, text=True))
        expected = Operator(reference).data
        np.testing.assert_allclose(Operator(parse(report['qasm3'])).data, expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(Operator(qasm2.loads(report['qasm2'], strict=True)).data,
                                   expected, atol=1e-12, rtol=0)
        actual = np.zeros(64, dtype=complex)
        for entry in report['run']['statevector']:
            actual[int(entry['basis'][::-1], 2)] = complex(entry['re'], entry['im'])
        np.testing.assert_allclose(actual, expected[:, 0], atol=1e-12, rtol=0)

    def test_controlled_and_powered_register_gates_broadcast_per_lane(self):
        from qiskit import QuantumCircuit

        two_controls = QuantumCircuit(6)
        two_controls.ccx(0, 2, 4)
        two_controls.ccx(1, 3, 5)
        user_gate = QuantumCircuit(6)
        user_gate.cx(0, 2)
        user_gate.cx(1, 3)
        roots = QuantumCircuit(6)
        roots.sx(0)
        roots.sx(1)
        cases = (
            ('ctrl(2) @ x q[0:1],q[2:3],q[4:5];', two_controls),
            ('ctrl @ single q[0:1],q[2:3];', user_gate),
            ('pow(0.5) @ x q[0:1];', roots),
            ('pow(2) @ cx q[0:1],q[1:2];', QuantumCircuit(6)),
        )
        header = 'OPENQASM 3.0; include "stdgates.inc"; gate single a { x a; } qubit[6] q; '
        for operation, reference in cases:
            with self.subTest(operation=operation):
                output = subprocess.run([BINARY, '--clifford-t', '--dump', '--opt=0'], input=header + operation,
                                        text=True, capture_output=True, check=True).stdout
                np.testing.assert_allclose(Operator(parse(output)).data, Operator(reference).data, atol=1e-12, rtol=0)

    def test_shared_predicates_and_toffoli_basis(self):
        header = 'OPENQASM 3.0; include "stdgates.inc"; '
        cases = (
            (2, 'cp(0.7853981633974483) q[0],q[1];', ['--width=3']),
            (2, 'negctrl @ p(-3*pi/4) q[0],q[1];', ['--width=4']),
            (3, 'cp(pi/4) q[0],q[1]; cp(pi/4) q[1],q[2]; tdg q[0]; '
                'cp(-pi/4) q[1],q[0]; ctrl @ t q[2],q[1];', []),
            (4, 'ccx q[0],q[1],q[3]; t q[0]; cx q[3],q[2]; ccx q[1],q[0],q[3];', []),
            (5, 'ccx q[0],q[1],q[2]; h q[2]; cx q[0],q[4]; ccx q[1],q[0],q[3];', []),
            (5, 'h q[4]; ctrl(3) @ x q[0],q[1],q[2],q[3]; h q[4];', ['--lower-mcx', '--width=5']),
            (4, 'ctrl(2) @ y q[0],q[1],q[3]; ctrl(2) @ z q[1],q[0],q[2];', []),
            (4, 'ccx q[0],q[1],q[2]; negctrl @ cx q[3],q[0],q[2];', []),
            (4, 'ccx q[0],q[1],q[2]; negctrl @ cx q[1],q[0],q[2];', []),
            (5, 'ctrl(3) @ x q[0],q[1],q[2],q[3]; ctrl(3) @ x q[1],q[2],q[0],q[4];', []),
            (6, 'negctrl @ ctrl(2) @ y q[0],q[1],q[2],q[3]; h q[2]; '
                'negctrl @ ctrl(2) @ z q[0],q[4],q[1],q[5];', ['--width=7']),
            (6, 'ctrl(3) @ x q[0],q[1],q[2],q[3]; h q[0]; '
                'ctrl(3) @ x q[4],q[1],q[0],q[5];', ['--width=7']),
            (6, 'ctrl(5) @ x q[0],q[1],q[2],q[3],q[4],q[5];', ['--lower-mcx']),
            (5, 'negctrl @ ctrl(2) @ x q[0],q[1],q[2],q[3];', ['--lower-mcx', '--width=5']),
        )
        for width, body, flags in cases:
            with self.subTest(body=body, flags=flags):
                src = header + f'qubit[{width}] q; ' + body
                target = [] if '--lower-mcx' in flags else ['--clifford-t']
                out = subprocess.check_output([BINARY, *target, *flags, '--dump'], input=src, text=True)
                expected = Operator(parse(src)).data
                actual = Operator(parse(out)).data[:, :2**width]
                np.testing.assert_allclose(actual[:len(expected)], expected, atol=1e-12, rtol=0)
                np.testing.assert_allclose(actual[len(expected):], 0, atol=1e-12, rtol=0)

    def test_every_measured_and_branch(self):
        from itertools import product

        # Compare full linear maps, including relative phases and scratch
        # rows. For each readout m the measure/reset pair is |0><m|.
        def branch(circuit, outcomes):
            result = Operator(np.eye(2**circuit.num_qubits))
            readings = iter(outcomes)
            for inst in circuit.data:
                gate = inst.operation
                wires = [circuit.find_bit(q).index for q in inst.qubits]
                if gate.name == 'measure':
                    bit = next(readings)
                    measured = wires
                    continue
                if gate.name == 'reset':
                    self.assertEqual(wires, measured)
                    gate = Operator([[1-bit, bit], [0, 0]])
                elif gate.name == 'if_else':
                    if bit != gate.condition[1]:
                        continue
                    gate = Operator(gate.blocks[0])
                result = result.compose(gate, qargs=wires)
            return np.exp(1j * float(circuit.global_phase)) * result.data

        cases = (
            (2, 2, 'cp(0.7853981633974483) q[0],q[1];', ['--width=3'], 1),
            (2, 2, 'cp(-pi/4) q[0],q[1];', ['--width=4'], 1),
            (3, 3, 'ccx q[0],q[1],q[2];', [], 1),
            (4, 3, 'ccx q[0],q[1],q[3]; t q[3]; cx q[3],q[2]; ccx q[1],q[0],q[3];',
             ['--input-width=3'], 1),
            (4, 3, 'ccx q[0],q[1],q[3]; cx q[3],q[2]; ccx q[1],q[0],q[3];',
             ['--output-width=3'], 1),
            (4, 4, 'negctrl @ ctrl(2) @ y q[0],q[1],q[2],q[3];', ['--width=6'], 2),
            (5, 5, 'ctrl(4) @ x q[0],q[1],q[2],q[3],q[4];', [], 1),
            (5, 5, 'ctrl(4) @ x q[0],q[1],q[2],q[3],q[4];', ['--width=7'], 2),
            (5, 5, 'ctrl(4) @ x q[0],q[1],q[2],q[3],q[4];', ['--lower-mcx'], 1),
            (5, 5, 'ctrl(3) @ x q[0],q[1],q[2],q[3]; h q[2]; '
                   'ctrl(3) @ z q[4],q[1],q[0],q[3];', ['--width=7'], 3),
        )
        for width, inputs, body, flags, count in cases:
            src = f'OPENQASM 3.0; include "stdgates.inc"; qubit[{width}] q; ' + body
            target = [] if '--lower-mcx' in flags else ['--clifford-t']
            out = subprocess.check_output([BINARY, '--use-mbu', '--dump', *target, *flags], input=src, text=True)
            circuit = parse(out)
            self.assertEqual(circuit.count_ops()['measure'], count)
            expected = Operator(parse(src)).data[:, :2**inputs] / np.sqrt(2**count)
            for outcomes in product((0, 1), repeat=count):
                with self.subTest(body=body, outcomes=outcomes):
                    actual = branch(circuit, outcomes)[:, :2**inputs]
                    np.testing.assert_allclose(actual[:len(expected)], expected, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(actual[len(expected):], 0, atol=1e-12, rtol=0)

    def test_clean_and_dirty_control_ladders_preserve_phase(self):
        # Compare every column for a dirty spectator, and every column
        # of the clean input subspace (including all scratch output rows).
        for k in range(3, 7):
            wires = ','.join(f'q[{i}]' for i in range(k+1))
            op = f'negctrl @ ctrl({k-1}) @ y {wires};'
            src = f'OPENQASM 3.0; include "stdgates.inc"; qubit[{k+2}] q; ' + op
            reference = Operator(parse(src)).data
            for flags in (['--clifford-t'], ['--clifford-t-ext', f'--input-width={k+1}']):
                with self.subTest(k=k, flags=flags):
                    out = subprocess.check_output([BINARY, *flags, '--dump'], text=True, input=src)
                    matrix = Operator(parse(out)).data
                    cols = len(reference) if len(flags) == 1 else len(reference) // 2
                    np.testing.assert_allclose(matrix[:, :cols], reference[:, :cols], atol=1e-12, rtol=0)

    def test_clean_target_isometries_in_both_directions(self):
        for k in range(2, 7):
            wires = ','.join(f'q[{i}]' for i in range(k+1))
            src = f'OPENQASM 3.0; include "stdgates.inc"; qubit[{k+1}] q; ctrl({k}) @ x {wires};'
            expected = Operator(parse(src)).data
            for boundary in ('input', 'output'):
                with self.subTest(k=k, boundary=boundary):
                    out = subprocess.check_output(
                        [BINARY, '--clifford-t', f'--{boundary}-width={k}', '--dump'], input=src, text=True)
                    error = Operator(parse(out)).data - expected
                    # Clean output promises constrain rows, clean input promises constrain columns.
                    relevant = error[:2**k, :] if boundary == 'output' else error[:, :2**k]
                    np.testing.assert_allclose(relevant, 0, atol=1e-12, rtol=0)

    def test_boundary_ands_fanout_and_controlled_phase(self):
        header = 'OPENQASM 3.0; include "stdgates.inc"; '
        for n, width, body in (
                (3, 2, 'ccx q[0],q[1],q[2];'),
                (4, 3, 'ccx q[0],q[1],q[3]; cx q[3],q[2]; ccx q[0],q[1],q[3];'),
                (5, 3, 'ctrl(3) @ x q[0],q[1],q[2],q[3];'),
                (5, 5, 'ccx q[0],q[1],q[2]; ccx q[0],q[1],q[3]; ccx q[0],q[1],q[4];'),
                (6, 4, 'ctrl(3) @ x q[0],q[1],q[2],q[3]; ctrl(3) @ x q[0],q[1],q[2],q[4];'),
                (4, 3, 'negctrl @ t q[0],q[1]; ctrl @ tdg q[1],q[2];'),
                (5, 3, 'ctrl(2) @ t q[0],q[1],q[2];'),
                (4, 4, 'ctrl(2) @ rz(pi/2) q[0],q[1],q[2];'),
                (6, 6, 'ctrl(5) @ ry(pi/2) q[0],q[1],q[2],q[3],q[4],q[5];')):
            src = header + f'qubit[{n}] q; ' + body
            reference = Operator(parse(src)).data
            flags = [f'--input-width={width}']
            if 'cx q[3],q[2]' in body:
                flags.append('--output-width=3')
            with self.subTest(body=body):
                out = subprocess.check_output([BINARY, '--clifford-t', '--dump', *flags], text=True, input=src)
                actual = Operator(parse(out)).data
                np.testing.assert_allclose(actual[:, :2**width], reference[:, :2**width], atol=1e-12, rtol=0)

    def test_controlled_half_angles_do_not_truncate(self):
        if 'Approximate synthesis: available' not in subprocess.check_output([BINARY, '--help'], text=True):
            self.skipTest('GridSynth is disabled')
        header = 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; '
        for gate in ('rz', 'p'):
            for decl, arg, expected in (('', '1', '1.0'), ('const angle[4] a = pi/8; ', 'a', 'pi/8')):
                with self.subTest(gate=gate, arg=arg):
                    op = 'ctrl(2) @ ' + gate + '({}) q[0],q[1],q[2];'
                    src = header + decl + op.format(arg)
                    compiled = subprocess.check_output(
                        [BINARY, '--clifford-t', '--dump'], input=src, text=True)
                    # The Qiskit importer rejects even unused const declarations.
                    gates = '\n'.join(line for line in compiled.splitlines() if not line.startswith('const '))
                    actual = Operator(parse(gates)).data
                    reference = Operator(parse(header + op.format(expected))).data
                    self.assertLess(np.linalg.norm(actual - reference, 2), 1e-9)

    def test_recursive_controlled_phases_without_workspace(self):
        if 'Approximate synthesis: available' not in subprocess.check_output([BINARY, '--help'], text=True):
            self.skipTest('GridSynth is disabled')
        for k in range(3, 6):
            wires = ','.join(f'q[{i}]' for i in range(k+1))
            src = f'OPENQASM 3.0; include "stdgates.inc"; qubit[{k+1}] q; ctrl({k}) @ x {wires};'
            result = json.loads(subprocess.check_output(
                [BINARY, '--clifford-t', '--cost', '--dump', '--json'], text=True, input=src))
            self.assertLess(result['t-count']['upper'], 400 * (k-2))
            self.assertEqual(result['width'], k+1)
            error = np.linalg.norm(Operator(parse(result['qasm3'])).data - Operator(parse(src)).data, 2)
            self.assertLess(error, (4*k) * 1e-10)

    def test_multi_controlled_rotations_and_clean_ancillas_preserve_unitaries(self):
        source = ('OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; '
                  'ctrl(3) @ x q[0],q[1],q[2],q[3]; '
                  'negctrl @ ctrl(2) @ ry(0.37) q[1],q[0],q[3],q[2];')
        reference = Operator(parse(source)).data
        for flags in ([], ['--width=5'], ['--width=6', '--cx-rx']):
            with self.subTest(flags=flags):
                output = subprocess.run([BINARY, *flags, '--dump'], input=source,
                                        text=True, capture_output=True, check=True).stdout
                compiled = Operator(parse(output)).data
                # Logical qubits keep their addresses. Every borrowed qubit
                # starts and ends in zero, regardless of the input state.
                np.testing.assert_allclose(compiled[:16, :16], reference, atol=1e-12, rtol=0)
                np.testing.assert_allclose(compiled[16:, :16], 0, atol=1e-12, rtol=0)

    def test_openqasm3_u_phase_is_relative_when_controlled(self):
        import json
        from qiskit import QuantumCircuit, qasm2
        from qiskit.quantum_info import Statevector

        source = ('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; '
                  'h q[0]; ctrl @ U(pi,0,pi) q[0],q[1];')
        for convention in ([], ['--legacy-u']):
            reference = QuantumCircuit(2)
            reference.h(0)
            if not convention:
                reference.p(np.pi/2, 0)
            reference.cx(0, 1)
            for target in (['--clifford-t'], ['--cx-u'], ['--cz-rx']):
                with self.subTest(convention=convention, target=target):
                    result = subprocess.run([BINARY, *target, *convention, '--dump', '--dump2', '--run', '--json'],
                                            input=source, text=True, capture_output=True, check=True)
                    outputs = json.loads(result.stdout)
                    matrix = Operator(reference).data
                    np.testing.assert_allclose(Operator(parse(outputs['qasm3'])).data, matrix, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(Operator(qasm2.loads(outputs['qasm2'], strict=True)).data,
                                               matrix, rtol=0, atol=1e-12)
                    state = np.zeros(4, dtype=complex)
                    for row in outputs['run']['statevector']:
                        state[int(row['basis'][::-1], 2)] = complex(row['re'], row['im'])
                    np.testing.assert_allclose(state, Statevector.from_instruction(reference).data, rtol=0, atol=1e-12)

        v2 = 'OPENQASM 2.0; qreg q[1]; U(pi,0,pi) q[0];'
        out = subprocess.run([BINARY, '--run', '--json'], input=v2, text=True,
                             capture_output=True, check=True).stdout
        [state] = json.loads(out)['statevector']
        self.assertAlmostEqual(state['re'], 1)
        self.assertAlmostEqual(state['im'], 0)

    def test_standard_controlled_gates_share_the_same_lowering_and_simulation(self):
        import json
        from qiskit import qasm2
        from qiskit.quantum_info import Statevector
        source = ('OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; '
                  'h q[1]; phase(pi/4) q[2]; cphase(pi/2) q[0],q[1]; '
                  'ch q[1],q[2]; crx(-pi/2) q[2],q[0]; cry(pi/2) q[1],q[2]; '
                  'crz(pi/2) q[1],q[2]; cu(pi/2,pi,pi/2,-pi/4) q[0],q[1]; '
                  'cswap q[1],q[2],q[0];')
        reference = parse(source)
        for flags in ([], ['--clifford-t'], ['--ecr-sx'], ['--tk2']):
            with self.subTest(flags=flags):
                answer = subprocess.run([BINARY, *flags, '--dump', '--dump2', '--run', '--json'],
                                        input=source, text=True, capture_output=True, check=True)
                outputs = json.loads(answer.stdout)
                np.testing.assert_allclose(Operator(parse(outputs['qasm3'])).data, Operator(reference).data,
                                           atol=1e-12, rtol=0)
                self.assertTrue(Operator(qasm2.loads(outputs['qasm2'], strict=True)).equiv(Operator(reference)))
                state = np.zeros(8, dtype=complex)
                for row in outputs['run']['statevector']:
                    state[int(row['basis'][::-1], 2)] = complex(row['re'], row['im'])
                np.testing.assert_allclose(state, Statevector.from_instruction(reference).data, atol=1e-12, rtol=0)

    def test_strict_qasm2_round_trip_expands_native_definitions_and_keeps_guards(self):
        from qiskit import qasm2
        source = (Path(__file__).resolve().parents[2] / 'tests/circuits/mbu-subroutines.qasm').read_text()
        result = subprocess.run([BINARY, '--clifford-t-ext=[s,sx,ecr]', '--dump2'], input=source, text=True,
                                capture_output=True, check=True)
        circuit = qasm2.loads(result.stdout, strict=True)
        self.assertEqual(circuit.num_qubits, 11)
        shot = subprocess.run([BINARY, '--run', '--json'], input=result.stdout, text=True,
                              capture_output=True, check=True)
        import json
        self.assertEqual([entry['basis'] for entry in json.loads(shot.stdout)['statevector']], ['11000000000'])

    def test_portable_and_superconducting_bases_preserve_unitaries(self):
        bases = {
            'cx-u': {'cx', 'u3'}, 'cx-sx': {'cx', 'rz', 'sx'},
            'cz-sx': {'cz', 'rz', 'sx'}, 'ecr-sx': {'ecr', 'rz', 'sx'},
            'cx-rx': {'cx', 'rx', 'rz'}, 'cz-rx': {'cz', 'rx', 'rz'},
            'iswap-rx': {'iswap', 'rx', 'rz'}, 'rxx-rx': {'rxx', 'rx', 'rz'},
            'rzz-rx': {'rzz', 'rx', 'rz'}, 'rigetti': {'iswap', 'rx', 'rz'},
            'ibm-eagle': {'ecr', 'id', 'rz', 'sx', 'x'},
            'ibm-heron': {'cz', 'id', 'rz', 'sx', 'x'},
            'ibm-heron-frac': {'cz', 'id', 'rz', 'sx', 'x', 'rx', 'rzz'},
        }
        circuits = [
            'ry(pi) q[2]; U(0.57,pi/3,-0.147) q[0]; cp(0.33) q[0],q[1];',
            'ccx q[2],q[1],q[0]; swap q[0],q[2];',
            'negctrl @ rx(0.33) q[2],q[1]; negctrl @ gphase(pi/7) q[1];',
        ]
        self.check_bases(bases, circuits)

    def test_ion_neutral_atom_and_xy_bases_preserve_unitaries(self):
        bases = {
            'tk2': {'u3', 'tk2'},
            'xxphase-rx': {'rz', 'rx', 'xxphase'},
            'aqt': {'r', 'rxx'}, 'iqm': {'prx', 'cz'},
            'quantinuum-h': {'rz', 'phasedx', 'zzphase'},
            'sqrtiswap-phxz': {'phxz', 'sqrt_iswap', 'sqrt_iswap_inv'},
            'google-sqrtiswap': {'phxz', 'sqrt_iswap', 'sqrt_iswap_inv'},
            'google-sycamore': {'phxz', 'syc'}, 'quera-gemini': {'phxz', 'cz'},
            'ionq-aria': {'gpi', 'gpi2', 'ms'}, 'ionq-forte': {'gpi', 'gpi2', 'zz'},
        }
        self.check_bases(bases, [
            'ry(pi/7) q[2]; U(0.57,pi/3,-0.147) q[0]; cp(0.33) q[0],q[1];',
            'ccx q[2],q[1],q[0]; cx q[2],q[0]; swap q[0],q[2];',
            'negctrl @ rx(0.33) q[2],q[1]; negctrl @ gphase(pi/7) q[1];',
        ])

    def check_bases(self, bases, circuits):
        from qiskit import qasm2
        for circuit in circuits:
            source = 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; ' + circuit
            expected = Operator(parse(source)).data
            for target, names in bases.items():
                with self.subTest(target=target, circuit=circuit):
                    outcome = subprocess.run([BINARY, '--legacy-u', '--' + target, '--no-cancel-swaps', '--dump'], input=source,
                                             text=True, capture_output=True, check=True)
                    compiled = parse(outcome.stdout)
                    self.assertLessEqual(set(compiled.count_ops()), names)
                    np.testing.assert_allclose(Operator(compiled).data, expected, atol=1e-12, rtol=0)
                    outcome = subprocess.run([BINARY, '--legacy-u', '--' + target, '--no-cancel-swaps', '--dump2'], input=source,
                                             text=True, capture_output=True, check=True)
                    # OpenQASM 2 omits the circuit's overall phase.
                    self.assertTrue(Operator(qasm2.loads(outcome.stdout, strict=True)).equiv(Operator(expected)))

    def test_fez_routes_cz_and_restores_the_state_of_intermediate_wires(self):
        from qiskit import QuantumCircuit
        import json

        help_text = subprocess.check_output([BINARY, '--help'], text=True)
        if 'FakeFez routing: available' not in help_text:
            self.skipTest('FakeFez submodule build is disabled')
        data = Path(__file__).resolve().parents[1] / 'vendor/qiskit-ibm-runtime/qiskit_ibm_runtime'
        config = json.loads((data / 'fake_provider/backends/fez/conf_fez.json').read_text())
        edges = set(map(tuple, config['coupling_map']))
        source = ('OPENQASM 3.0; include "stdgates.inc"; const int n = 16; '
                  'qubit[n] a; h a[1]; qubit b; cx a[0], b;')
        result = subprocess.run([BINARY, '--fez', '--dump'], input=source, text=True,
                                capture_output=True, check=True)
        self.assertIn('qubit[16] a;', result.stdout)
        compiled = parse(result.stdout.replace('const int n = 16;', ''))
        self.assertEqual(compiled.num_qubits, config['n_qubits'])
        self.assertLessEqual(set(compiled.count_ops()), set(config['basis_gates']))
        self.assertGreater(compiled.count_ops()['cz'], 1)
        for instruction in compiled.data:
            if instruction.operation.name == 'cz':
                self.assertIn(tuple(compiled.find_bit(q).index for q in instruction.qubits), edges)

        # Include path intermediates with arbitrary input states in the matrix
        # comparison, while discarding completely idle backend wires.
        active = sorted({compiled.find_bit(q).index for instr in compiled.data for q in instr.qubits})
        local = {address: i for i, address in enumerate(active)}
        reduced = QuantumCircuit(len(active), global_phase=compiled.global_phase)
        for instruction in compiled.data:
            reduced.append(instruction.operation, [local[compiled.find_bit(q).index] for q in instruction.qubits])
        reference = QuantumCircuit(len(active))
        reference.h(local[1])
        reference.cx(local[0], local[16])
        np.testing.assert_allclose(Operator(reduced).data, Operator(reference).data, atol=1e-12, rtol=0)

    def test_fez_reuses_one_route_for_a_two_qubit_decomposition(self):
        from qiskit import QuantumCircuit

        help_text = subprocess.check_output([BINARY, '--help'], text=True)
        if 'FakeFez routing: available' not in help_text:
            self.skipTest('FakeFez submodule build is disabled')
        source = ('OPENQASM 3.0; include "stdgates.inc"; qubit[5] q; '
                  'rzz(pi/7) q[0], q[4];')
        result = subprocess.run([BINARY, '--fez', '--dump'], input=source, text=True,
                                capture_output=True, check=True)
        compiled = parse(result.stdout)
        self.assertEqual(compiled.count_ops()['cz'], 20)
        reduced = QuantumCircuit(5, global_phase=compiled.global_phase)
        for instruction in compiled.data:
            addresses = [compiled.find_bit(q).index for q in instruction.qubits]
            if instruction.operation.name == 'cz':
                self.assertEqual(abs(addresses[0] - addresses[1]), 1)
            reduced.append(instruction.operation, addresses)
        reference = QuantumCircuit(5)
        reference.rzz(np.pi / 7, 0, 4)
        np.testing.assert_allclose(Operator(reduced).data, Operator(reference).data, atol=1e-12, rtol=0)

    def test_exact_unitaries_including_global_phase(self):
        gates = ['h q[0]', 'x q[0]', 'y q[0]', 'z q[0]', 'sx q[0]', 'cy q[0],q[1]',
                 'ccx q[0],q[1],q[2]', 'swap q[2],q[0]', 'negctrl @ gphase(pi/4) q[0]',
                 'negctrl @ x q[2],q[0]', 'negctrl @ cx q[2],q[0],q[1]']
        for k in range(-8, 9):
            gates.extend(f'{name}(({k})*pi/4) q[1]' for name in ('rx', 'ry', 'rz', 'p'))
            gates.append(f'U(({k})*pi/4, -pi/2, pi/4) q[1]')
            if k % 2 == 0:
                gates.append(f'cp(({k})*pi/4) q[0],q[2]')
        for gate in gates:
            with self.subTest(gate=gate):
                source = 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; ' + gate + ';'
                outcome = subprocess.run([BINARY, '--legacy-u', '--clifford-t', '--no-cancel-swaps', '--dump'], input=source,
                                         text=True, capture_output=True, check=True)
                compiled = parse(outcome.stdout)
                self.assertLessEqual(set(compiled.count_ops()), {'h', 's', 'sdg', 't', 'tdg', 'cx'})
                np.testing.assert_allclose(Operator(compiled).data, Operator(parse(source)).data,
                                           atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
