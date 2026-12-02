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
            'classical-integer-dataflow', 'logical-integer-feedback',
        }
        self.assertTrue(names <= {case['name'] for case in MANIFEST['cases']})
        for case in MANIFEST['cases']:
            if case['name'] in names:
                with self.subTest(case=case['name']):
                    run_case(case, [BINARY])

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
