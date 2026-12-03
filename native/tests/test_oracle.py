"""Check native output against the existing Python conformance oracle."""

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
            self.skipTest('GridSynth submodule build is disabled')
        case, = [case for case in MANIFEST['cases'] if case['name'] == 'per-rotation-approximation-budget']
        run_case(case, [BINARY])
        from qiskit import QuantumCircuit
        for eps in (1e-5, 1e-10):
            for gate, angle in [('rz', -0.715), ('rx', np.pi/7), ('ry', np.pi/16), ('p', 0.31337)]:
                with self.subTest(eps=eps, gate=gate):
                    source = ('OPENQASM 3.0; include "stdgates.inc"; qubit q; '
                              f'const float[64] theta = {angle}; {gate}(theta) q;')
                    outcome = subprocess.run([BINARY, '--clifford-t', '--dump', '--eps', str(eps)],
                                             input=source, text=True, capture_output=True, check=True)
                    reference = QuantumCircuit(1)
                    getattr(reference, gate)(angle, 0)
                    error = np.linalg.norm(Operator(parse(outcome.stdout.replace(f"const float[64] theta = {angle};", ""))).data - Operator(reference).data, 2)
                    self.assertLessEqual(error, eps)

    def test_gate_definition_substitutes_parameters_and_wire_order(self):
        source = ('OPENQASM 3.0; include "stdgates.inc"; '
                  'gate own(a) c,t { p(a) t; cx c,t; gphase(-pi/4); } '
                  'qubit[3] q; own(pi/4) q[2],q[0];')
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
                outcome = subprocess.run([BINARY, '--clifford-t', '--dump'], input=source,
                                         text=True, capture_output=True, check=True)
                compiled = parse(outcome.stdout)
                self.assertLessEqual(set(compiled.count_ops()), {'h', 's', 'sdg', 't', 'tdg', 'cx'})
                np.testing.assert_allclose(Operator(compiled).data, Operator(parse(source)).data,
                                           atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
