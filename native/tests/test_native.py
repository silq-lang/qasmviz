from fractions import Fraction
import json
from pathlib import Path
from shutil import which
import subprocess
import sys
import tempfile
import unittest

BINARY = str(Path(sys.argv.pop(1)).resolve())
ROOT = Path(__file__).resolve().parents[2]
HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


def cli(source, *args, check=True):
    return subprocess.run([BINARY, *args], input=source, text=True, capture_output=True, check=check)


def host_option(directory, plugin):
    root = Path(directory)
    (root / 'host.c').write_text(plugin)
    subprocess.run(['cc', '-shared', '-fPIC', '-I', str(ROOT / 'native/include'),
                    str(root / 'host.c'), '-o', str(root / 'host.so')], check=True, capture_output=True)
    return '--host-library=' + str(root / 'host.so')


class NativeTests(unittest.TestCase):
    def test_python_state_format_and_bit_order(self):
        modes = [[], ['--no-qblaze']]
        if 'qblaze: available' in cli('', '--help').stdout:
            modes.append(['--use-qblaze', '--qblaze-threads=1'])
        src = HEADER + 'qubit[2] q; h q; s q[0]; tdg q[1];'
        read = HEADER + 'qubit[3] q; bit[2] a; bit b; x q[0]; a = measure q[0:1]; b = measure q[2];'
        text = """ √0.2500000 ∠0.0000000  · |00⟩
+√0.2500000 ∠-0.7853982 · |01⟩
+√0.2500000 ∠1.5707963  · |10⟩
+√0.2500000 ∠0.7853982  · |11⟩
"""
        for args in modes:
            with self.subTest(args=args):
                self.assertEqual(cli(src, '--run', *args).stdout, text)
                self.assertEqual(cli(read, '--run', *args).stdout, 'classical bits: 100\n √1.0000000  · |100⟩\n')
                state = dict(clbits='100', statevector=[dict(basis='100', re=1.0, im=0.0)])
                self.assertEqual(cli(read, '--run', '--json', *args).stdout, json.dumps(state, indent=2) + '\n')
                self.assertEqual(json.loads(cli(read, '--shots=3', '--json', *args).stdout)['counts'], {'100': 3})
                ordered = json.loads(cli(src, '--run', '--json', *args).stdout)
                self.assertEqual([v['basis'] for v in ordered['statevector']], ['00', '01', '10', '11'])
                scaled = cli(HEADER + 'qubit[4] q; h q;', '--run', *args).stdout
                self.assertEqual(scaled.splitlines()[0], ' √0.6250000e-1  · |0000⟩')
                self.assertEqual(scaled.splitlines()[-1], '+√0.6250000e-1  · |1111⟩')

    def test_qblaze_selection_and_width_fallback(self):
        flags = (('--no-qblaze', '--use-qblaze', '--run'), ('--use-qblaze',),
                 ('--no-qblaze', '--qblaze-threads=1', '--run'), ('--qblaze-threads=0', '--run'))
        for args in flags:
            self.assertEqual(cli(HEADER + 'qubit q;', *args, check=False).returncode, 2)
        wide = HEADER + 'qubit[4096] q; x q[4095];'
        out = cli(wide, '--run', '--json').stdout
        self.assertEqual(json.loads(out)['statevector'][0]['basis'], '0' * 4095 + '1')
        self.assertEqual(out, cli(wide, '--run', '--no-qblaze', '--json').stdout)
        failure = cli(wide, '--run', '--use-qblaze', check=False)
        self.assertEqual(failure.returncode, 2)
        if 'qblaze: available' in cli('', '--help').stdout:
            self.assertIn('qubit limit', failure.stderr)
        else:
            self.assertIn('QBLAZE=1', failure.stderr)

    def test_qblaze_sparse_gate_and_measurement_parity(self):
        if 'qblaze: available' not in cli('', '--help').stdout:
            self.skipTest('qblaze is disabled')
        src = HEADER + """qubit[131] q; h q[0]; cx q[0],q[130]; h q[65]; x q[64];
negctrl @ x q[65],q[127]; ccx q[64],q[65],q[128]; cswap q[0],q[65],q[129];
cp(-0.37) q[130],q[64]; gphase(0.219); negctrl @ gphase(0.61) q[0];
ctrl @ ry(0.31) q[0],q[129]; U(0.78,0.19,-0.49) q[64]; ry(pi) q[1];"""
        measured = src + 'bit b = measure q[130]; if (b) { x q[2]; } reset q[65];'
        for program in (src, measured):
            args = ('--run', '--seed=13', '--json')
            default = cli(program, *args).stdout
            self.assertEqual(default, cli(program, *args, '--use-qblaze').stdout)
            actual = json.loads(default)
            expected = json.loads(cli(program, *args, '--no-qblaze').stdout)
            self.assertEqual(actual['clbits'], expected['clbits'])
            for a, b in zip(actual['statevector'], expected['statevector'], strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), places=11)

    def test_seeded_shots_report_correlated_bits_and_typed_results(self):
        source = HEADER + """qubit[2] q; output bit[2] bits; output int[8] score;
h q[0]; bits[0] = measure q[0];
if (bits[0]) { x q[1]; }
bits[1] = measure q[1]; score = int(bits) - 1;
"""
        args = ('--shots=256', '--seed=17', '--json')
        reply = cli(source, *args)
        self.assertEqual(cli(source, *args).stdout, reply.stdout)
        report = json.loads(reply.stdout)
        self.assertEqual(report['shots'], 256)
        self.assertEqual(set(report['counts']), {'00', '11'})
        self.assertEqual(sum(report['counts'].values()), 256)
        self.assertTrue(96 < report['counts']['11'] < 160)
        self.assertEqual(report['outcomes'], [
            {'clbits': bits, 'outputs': {'bits': bits, 'score': score}, 'count': report['counts'][bits]}
            for bits, score in (('00', -1), ('11', 2))
        ])
        single = json.loads(cli(source, '--run', '--seed=17', '--json').stdout)
        first = json.loads(cli(source, '--shots=1', '--seed=17', '--json').stdout)
        self.assertEqual(first['counts'], {single['clbits']: 1})
        self.assertEqual(first['outcomes'][0]['outputs'], single['outputs'])
        combined = json.loads(cli(source, '--shots=1', '--seed=17', '--json', '--dump', '--cost').stdout)
        self.assertEqual(combined['run'], first)
        self.assertEqual(combined['measurements'], {'lower': 2, 'upper': 2})
        self.assertIn('OPENQASM 3.0', combined['qasm3'])

    def test_sampling_without_bit_registers_and_seed_validation(self):
        source = HEADER + 'qubit q; x q;'
        self.assertEqual(json.loads(cli(source, '--shots', '3', '--json').stdout),
                         {'shots': 3, 'counts': {'': 3}})
        self.assertIn('(no classical bits): 3', cli(source, '--shots=3').stdout)
        for args in (('--shots=0',), ('--seed=1',), ('--shots=1', '--seed=-1'),
                     ('--run', '--seed=4294967296')):
            self.assertEqual(cli(source, *args, check=False).returncode, 2)

    def test_dense_measurement_collapses_and_resets_all_wires(self):
        source = HEADER + '''qubit[12] q; bit[12] before; bit[12] after;
h q; before = measure q; reset q; after = measure q; gphase(pi/2);
'''
        report = json.loads(cli(source, '--run', '--seed=29', '--json').stdout)
        self.assertEqual(report['clbits'][12:], '0' * 12)
        self.assertGreater(report['clbits'][:12].count('1'), 0)
        [state] = report['statevector']
        self.assertEqual(state['basis'], '0' * 12)
        self.assertAlmostEqual(complex(state['re'], state['im']), 1j)

    def test_inputs_specialize_rotations_and_simulation_returns_typed_outputs(self):
        source = HEADER + """input float[64] theta; input bool flip;
output int[16] score; output bit[2] readout; output bool marked;
qubit[2] q;
rx(theta) q[0];
if (flip) { x q[1]; }
readout = measure q; score = 10 + int[2](readout); marked = flip;
"""
        reply = cli(source, '--run', check=False)
        self.assertIn('--input theta=VALUE', reply.stderr)
        reply = cli(source, '--clifford-t', '--input=theta=pi', '--input', 'flip=true',
                    '--run', '--dump', '--json')
        output = json.loads(reply.stdout)
        self.assertIn('const float[64] theta = pi;', output['qasm3'])
        self.assertIn('output int[16] score;', output['qasm3'])
        self.assertEqual(output['run']['outputs'], {'score': 9, 'readout': '11', 'marked': True})
        self.assertEqual(json.loads(cli(output['qasm3'], '--run', '--json').stdout), output['run'])

    def test_inputs_can_remain_symbolic_for_bounds(self):
        source = HEADER + 'input bool decision; qubit q; if (decision) t q;'
        report = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
        bound = json.loads(cli(source, '--input=decision=false', '--clifford-t', '--json').stdout)
        self.assertEqual(bound['t-count'], {'lower': 0, 'upper': 0})
        self.assertIn('undeclared input', cli(source, '--input=other=1', check=False).stderr)

    def test_periodic_integer_angles_lower_using_only_the_required_low_bits(self):
        source = HEADER + """input int[64] cycles; qubit[1] q; h q[0];
p(cycles*pi/4) q[0];
rz(pi/2+cycles*pi/4) q[0];
"""
        report = json.loads(cli(source, '--clifford-t', '--max-loop-variants=24', '--dump', '--cost', '--json').stdout)
        self.assertIn('uint[3](cycles)', report['qasm3'])
        self.assertIn('uint[4](cycles)', report['qasm3'])
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 2})
        self.assertEqual(json.loads(cli(source, '--json').stdout)['t-count'], report['t-count'])
        for cycles in (-25, -8, -1, 0, 1, 8, 25):
            flags = ('--input=cycles=' + str(cycles), '--run', '--json')
            raw = json.loads(cli(source, *flags).stdout)['statevector']
            lowered = json.loads(cli(report['qasm3'], *flags).stdout)['statevector']
            for a, b in zip(raw, lowered, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))
    def test_dyadic_runtime_angles_keep_exact_low_bits_of_wide_integer_expressions(self):
        source = HEADER + """input int[128] a; input int[128] b; qubit q; h q;
rz(2*pi - (a*a - b)*pi/4) q;
p(a*pi/2 + b*b*pi/4) q;
"""
        lowered = cli(source, '--clifford-t', '--max-loop-variants=1', '--dump').stdout
        self.assertIn('uint[4](int((a*a - b)))', lowered)
        self.assertIn('if (__qasmviz_rotation_', lowered)
        for a, b in [(3, 2), (-6, 9), (2**61 + 13, -2**70 + 11)]:
            run = ('--run', '--json')
            raw = json.loads(cli(source, '--input=a=' + str(a % 16), '--input=b=' + str(b % 16),
                                 *run).stdout)['statevector']
            for circuit in (source, lowered):
                actual = json.loads(cli(circuit, '--input=a=' + str(a), '--input=b=' + str(b),
                                        *run).stdout)['statevector']
                for expected, state in zip(raw, actual, strict=True):
                    self.assertEqual(expected['basis'], state['basis'])
                    self.assertAlmostEqual(complex(expected['re'], expected['im']), complex(state['re'], state['im']))

    def test_nonbinary_angle_period_specializes_negative_and_positive_residues(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + 'input int[64] cycles; qubit q; h q; p(cycles*pi*2/3) q;'
        report = json.loads(cli(source, '--clifford-t', '--max-loop-variants=3', '--eps=1e-7',
                                '--dump', '--cost', '--json').stdout)
        self.assertIn('cycles % 3', report['qasm3'])
        self.assertIsNotNone(report['t-count']['upper'])
        for cycles in (-11, -10, -9, 9, 10, 11):
            flags = ('--input=cycles=' + str(cycles), '--run', '--json')
            raw = json.loads(cli(source, *flags).stdout)['statevector']
            lowered = json.loads(cli(report['qasm3'], *flags).stdout)['statevector']
            for a, b in zip(raw, lowered, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=2e-7)

    def test_nondyadic_angle_feedback_reduces_wide_integer_terms_before_approximation(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input int[128] n; qubit[2] q; h q;
crz((n*n+1)*pi/7 + (n-1)*pi/3) q[0],q[1];
"""
        lowered = cli(source, '--clifford-t', '--max-loop-variants=1', '--eps=1e-5', '--dump').stdout
        self.assertIn('% 84', lowered)
        self.assertIn('if (__qasmviz_rotation_', lowered)
        for n in (-2**61+27, -9, 13, 2**61+67):
            run = ('--input=n=' + str(n), '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            actual = json.loads(cli(lowered, *run).stdout)['statevector']
            for a, b in zip(raw, actual, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=1e-5)

    def test_fixed_point_angle_feedback_uses_bits_when_whole_value_dispatch_is_too_large(self):
        source = HEADER + 'input angle[3] turn; qubit q; h q; p(turn) q;'
        result = json.loads(cli(source, '--clifford-t', '--max-loop-variants=1', '--dump', '--cost', '--json').stdout)
        self.assertIn('if (turn[0])', result['qasm3'])
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 1})
        for value in ('-pi/4', '0', '3*pi/4'):
            flags = ('--input=turn=' + value, '--run', '--json')
            raw = json.loads(cli(source, *flags).stdout)['statevector']
            lowered = json.loads(cli(result['qasm3'], *flags).stdout)['statevector']
            for a, b in zip(raw, lowered, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_wide_fixed_point_controlled_rotation_replays_within_epsilon(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + 'input angle[12] turn; qubit[2] q; h q; crz(turn) q[0],q[1];'
        lowered = cli(source, '--clifford-t', '--eps=1e-6', '--max-loop-variants=8', '--dump').stdout
        self.assertIn('if (turn[11])', lowered)
        flags = ('--input=turn=3.921', '--run', '--json')
        raw = json.loads(cli(source, *flags).stdout)['statevector']
        actual = json.loads(cli(lowered, *flags).stdout)['statevector']
        for a, b in zip(raw, actual, strict=True):
            self.assertEqual(a['basis'], b['basis'])
            self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=1e-6)

    def test_continuous_runtime_rotations_compile_and_keep_phase_for_large_angles(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + 'input float[64] theta; qubit q; h q; rz(theta) q;'
        flags = ('--clifford-t', '--eps=1e-5', '--max-loop-variants=1')
        lowered = cli(source, *flags, '--dump').stdout
        self.assertIn('uint[', lowered)
        self.assertIn('if (__qasmviz_rotation_', lowered)
        for value in ('0.37', '-0.37', '8.4', '1e250', '-1e250'):
            run = ('--input=theta=' + value, '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            for circuit, options in ((lowered, ()), (source, flags)):
                actual = json.loads(cli(circuit, *options, *run).stdout)['statevector']
                for a, b in zip(raw, actual, strict=True):
                    self.assertEqual(a['basis'], b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=1e-5)

        loop = HEADER + ('qubit q; float[64] theta = 0.37; '
                         'for int i in [0:1] { rx(theta) q; theta += 0.25; }')
        report = json.loads(cli(loop, *flags, '--dump', '--run', '--json').stdout)
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])

    def test_runtime_euler_rotation_preserves_global_and_controlled_phases(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        inputs = 'input float[64] theta; input float[64] phi; qubit[2] q;'
        cases = [
            'OPENQASM 3.0; ' + inputs + 'U(theta,phi,-theta) q[0];',
            HEADER + inputs + (
                'h q[0]; u2(theta,phi) q[1]; ctrl @ U(theta,phi,pi/4) q[0],q[1]; '
                'negctrl @ u3(theta/2,pi/2,phi) q[0],q[1]; cu(theta,phi,0,-theta) q[0],q[1];'),
        ]
        for source in cases:
            lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
            self.assertIn('include "stdgates.inc";', lowered)
            self.assertIn('if (__qasmviz_rotation_', lowered)
            for theta, phi in [('0.37', '-1.21'), ('8.4', '0.83')]:
                run = ('--input=theta=' + theta, '--input=phi=' + phi, '--run', '--json')
                raw = json.loads(cli(source, *run).stdout)['statevector']
                actual = json.loads(cli(lowered, *run).stdout)['statevector']
                for a, b in zip(raw, actual, strict=True):
                    self.assertEqual(a['basis'], b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=3e-5)

    def test_fixed_point_and_integer_euler_gates_lower_without_approximate_synthesis(self):
        source = HEADER + """input angle[2] turn; input int[128] n; qubit[2] q; h q;
array[angle[2], 2] offsets = {pi/2, -pi/2};
U(n*n*pi/4, offsets[n % 2], -turn) q[1];
ctrl @ U(turn, pi, -turn) q[0],q[1];
"""
        lowered = cli(source, '--clifford-t', '--max-loop-variants=1', '--dump').stdout
        self.assertIn('angle[2] __qasmviz_rotation_', lowered)
        self.assertIn('turn[0]', lowered)
        self.assertIn('uint[4](int(n*n))', lowered)
        for turn in ('0', 'pi/2', 'pi', '3*pi/2'):
            run = ('--input=turn=' + turn, '--input=n=9', '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            actual = json.loads(cli(lowered, *run).stdout)['statevector']
            for a, b in zip(raw, actual, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_runtime_clifford_t_rotations_broadcast_on_fixed_and_runtime_ranges(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + (
            'input float[64] theta; input int[32] last; qubit[4] q; h q; '
            'negctrl @ ry(theta) q[0:1], q[3]; ctrl @ U(theta,pi/2,0) q[{0,1}], q[2]; '
            'rz(-theta) q[0:last];')
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertIn('for int __qasmviz_lane_', lowered)
        self.assertNotIn('ctrl @', lowered)
        for last in (0, 2, 3):
            run = ('--input=theta=-0.37', '--input=last=' + str(last), '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            actual = json.loads(cli(lowered, *run).stdout)['statevector']
            for a, b in zip(raw, actual, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=3e-5)

    def test_clifford_t_accepts_runtime_array_elements_casts_and_math_functions(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input int[64] index; qubit q; h q;
array[float[64], 2] samples = {0.7, -0.3};
complex[float[64]] value = complex[float[64]](samples[index]) + 0.2im;
ry(sin(real(value)) + arctan(float[64](index))) q;
rz(imag(value) + samples[index]) q;
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertIn('sin(real(value))', lowered)
        for index in (0, 1):
            run = ('--input=index=' + str(index), '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            actual = json.loads(cli(lowered, *run).stdout)['statevector']
            for a, b in zip(raw, actual, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=2e-5)

    def test_hardware_single_qubit_rotations_can_keep_runtime_parameters(self):
        source = HEADER + """input float[64] theta; qubit[5] q;
rx(theta+0.125) q[0]; ry(theta) q[1]; h q[2]; rz(theta) q[2];
x q[3]; p(theta) q[3]; U(theta,theta/2,-theta) q[4];
"""
        targets = ['--cx-u', '--tk2', '--cx-rx', '--cz-sx', '--aqt', '--iqm', '--quantinuum-h',
                   '--google-sycamore', '--ionq-aria']
        if 'FakeFez routing: available' in cli('', '--help').stdout:
            targets.append('--fez')
        run_flags = ('--input=theta=-0.63', '--run', '--json')
        original = json.loads(cli(source, *run_flags).stdout)['statevector']
        for target in targets:
            with self.subTest(target=target):
                report = json.loads(cli(source, target, '--dump', '--cost', '--show', '--json').stdout)
                self.assertIn('float[64](theta', report['qasm3'])
                self.assertIn('float[64](theta', report['diagram'])
                self.assertIsNotNone(report['depth'])
                actual = json.loads(cli(report['qasm3'], *run_flags).stdout)['statevector']
                for a, b in zip(original, actual, strict=True):
                    self.assertEqual(a['basis'].ljust(len(b['basis']), '0'), b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_hardware_pair_rotations_and_controls_can_keep_runtime_parameters(self):
        source = HEADER + """input float[64] theta; qubit[3] q;
h q[0]; h q[1]; x q[2];
rzz(theta/2) q[0],q[2]; rxx(theta) q[1],q[2]; ryy(-theta) q[0],q[1];
cp(theta) q[0],q[1]; ctrl @ U(theta,2*theta,theta/3) q[1],q[2];
negctrl @ rx(theta) q[0],q[2]; cry(theta) q[0],q[2]; crz(-theta) q[1],q[0];
negctrl @ gphase(theta) q[1];
"""
        targets = ['--cx-u', '--tk2', '--rxx-rx', '--ecr-sx', '--xxphase-rx', '--quantinuum-h',
                   '--ionq-forte', '--google-sqrtiswap']
        if 'FakeFez routing: available' in cli('', '--help').stdout:
            targets.append('--fez')
        run_flags = ('--input=theta=0.37', '--run', '--json')
        original = json.loads(cli(source, *run_flags).stdout)['statevector']
        for target in targets:
            with self.subTest(target=target):
                report = json.loads(cli(source, target, '--dump', '--cost', '--json').stdout)
                self.assertIsNotNone(report['depth'])
                self.assertGreater(report['2q-count']['lower'], 0)
                actual = json.loads(cli(report['qasm3'], *run_flags).stdout)['statevector']
                for a, b in zip(original, actual, strict=True):
                    self.assertEqual(a['basis'].ljust(len(b['basis']), '0'), b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_quantum_array_declarations_are_equivalent_to_registers(self):
        body = """const int width_ = 2;
def flip(qubit[2] wires) { x wires; }
array[qubit, width_] q; flip(q);
bit[2] b = measure q;"""
        direct = body.replace('array[qubit, width_] q', 'qubit[width_] q')
        output = json.loads(cli(HEADER + body, '--clifford-t', '--dump2', '--run', '--cost', '--json').stdout)
        expected = json.loads(cli(HEADER + direct, '--clifford-t', '--dump2', '--run', '--cost', '--json').stdout)
        self.assertEqual(output, expected)
        invalid = cli(HEADER + 'array[qubit,2,2] q;', check=False)
        self.assertIn('one register dimension', invalid.stderr)

    def test_concatenated_aliases_capture_dynamic_qubit_and_bit_indices(self):
        source = HEADER + """qubit[2] a; qubit[2] b;
x a[0]; bit pick = measure a[0];
let selected = a[int(pick)] ++ b[0];
pick = false;
x selected;
output bit[2] left; output bit[2] right;
pick = measure a[0];
let destination = left[int(pick)] ++ right[0];
pick = false;
measure a -> destination;
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['statevector'][0]['basis'], '1110')
        self.assertEqual(result['run']['outputs'], {'left': '10', 'right': '01'})
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = source.replace('a[int(pick)]', 'a[2+int(pick)]')
        self.assertIn('index out of range', cli(invalid, '--run', check=False).stderr)

    def test_variable_length_qubit_aliases_capture_their_wires_at_declaration(self):
        prefix = HEADER + """input int[64] finish; qubit[4] q; qubit tail;
int[64] last = finish;
let picked = q[0:last] ++ tail;
last = 0;
"""
        broadcast = prefix + 'x picked;'
        bounds = json.loads(cli(broadcast, '--cost', '--json').stdout)
        self.assertEqual(bounds['gate-count'], {'lower': 2, 'upper': 5})
        source = prefix + 'x picked[-1]; cx picked[{0,-1}], q[{2,1}]; x picked[-2];'
        lowered = cli(source, '--clifford-t', '--dump').stdout
        self.assertIn('let picked = q[0:last] ++ tail;', lowered)
        self.assertRegex(lowered, r'picked\[\(?-2\)?\]')
        for last, all_wires, selected in [(1, '11001', '00001'), (3, '11111', '01011')]:
            run = ('--input=finish=' + str(last), '--run', '--json')
            all_state = json.loads(cli(broadcast, *run).stdout)['statevector']
            self.assertEqual([item['basis'] for item in all_state], [all_wires])
            for circuit in (source, lowered):
                state = json.loads(cli(circuit, *run).stdout)['statevector']
                self.assertEqual([item['basis'] for item in state], [selected])
        overlap = prefix.replace('++ tail', '++ q[1]') + 'x picked[0];'
        self.assertIn('overlapping quantum alias parts',
                      cli(overlap, '--input=finish=1', '--run', check=False).stderr)

    def test_targeted_broadcasts_pair_variable_length_aliases_and_ranges(self):
        source = HEADER + """input int[64] last; qubit[4] q; qubit tail; qubit[5] target;
int[64] stop = last;
let picked = q[0:stop] ++ tail; stop = 0;
x picked;
cx picked, target[last+1:-1:0];
"""
        result = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertIn('for int __qasmviz_lane_', result['qasm3'])
        self.assertEqual(result['cx-count'], {'lower': 2, 'upper': 5})
        for last in (0, 2, 3):
            run = ('--input=last=' + str(last), '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)
            actual = json.loads(cli(result['qasm3'], *run).stdout)
            self.assertEqual(raw['clbits'], actual['clbits'])
            for a, b in zip(raw['statevector'], actual['statevector'], strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_variable_length_classical_aliases_capture_reads_writes_and_measurements(self):
        source = HEADER + """input int[64] last; output bit[4] prefix; output bit[2] suffix; qubit[2] q;
int[64] stop = last;
let selected = prefix[0:stop] ++ suffix;
stop = 0;
selected[-3] = true;
x q[0]; measure q -> selected[-2:];
h q[0]; p(int(selected[-3])*pi/4) q[0];
"""
        lowered = cli(source, '--clifford-t', '--max-loop-variants=1', '--dump').stdout
        self.assertIn('let selected = prefix[0:stop] ++ suffix;', lowered)
        self.assertIn('if (__qasmviz_rotation_', lowered)
        for last, bits in ((0, '0001'), (3, '1000')):
            run = ('--input=last=' + str(last), '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)
            actual = json.loads(cli(lowered, *run).stdout)
            self.assertEqual(raw['outputs'], {'prefix': bits, 'suffix': '01'})
            self.assertEqual(actual['outputs'], raw['outputs'])
            for a, b in zip(raw['statevector'], actual['statevector'], strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))
        immutable = source.replace('output bit[4] prefix;', 'const bit[4] prefix = "0000";')
        self.assertIn('cannot write a constant bit through an alias',
                      cli(immutable, '--input=last=1', '--run', check=False).stderr)

    def test_continuous_controlled_euler_broadcast_preserves_lane_order(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input int[64] last; input float[64] theta; qubit[3] q; qubit tail; qubit target;
let picked = q[0:last] ++ tail; h picked;
ctrl @ U(theta,pi/2,0) picked,target;
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertIn('for int __qasmviz_lane_', lowered)
        run = ('--input=last=2', '--input=theta=0.37', '--run', '--json')
        def amplitudes(circuit):
            return {entry['basis']: complex(entry['re'], entry['im'])
                    for entry in json.loads(cli(circuit, *run).stdout)['statevector']}

        raw, actual = amplitudes(source), amplitudes(lowered)
        for basis in raw.keys() | actual.keys():
            self.assertAlmostEqual(raw.get(basis, 0), actual.get(basis, 0), delta=4e-5)

    def test_sparse_simulation_keeps_high_bits_and_controlled_phases(self):
        source = HEADER + """qubit[130] q;
x q[129]; cx q[129],q[63];
bit b = measure q[63]; reset q[63];
if (b) x q[64];
h q[0]; ctrl @ gphase(pi/4) q[129];
"""
        report = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(report['clbits'], '1')
        suffix = '0'*63 + '1' + '0'*64 + '1'
        self.assertEqual([state['basis'] for state in report['statevector']], ['0'+suffix, '1'+suffix])
        for state in report['statevector']:
            self.assertAlmostEqual(complex(state['re'], state['im']), 0.5+0.5j)

    def test_array_inputs_specialize_gates_and_outputs_preserve_shape(self):
        source = HEADER + """input array[int[8], 2, 2] data;
output array[int[8], 2, 2] result;
qubit q; x q; p(data[0,1]*pi/4) q;
result[0] = data[1]; result[1,0] = data[0,0] + 5;
"""
        self.assertIn('--input data=VALUE', cli(source, '--run', check=False).stderr)
        reply = json.loads(cli(source, '--clifford-t', '--input=data={{1,2},{3,4}}', '--run', '--dump', '--json').stdout)
        self.assertEqual(reply['run']['outputs']['result'], [[3, 4], [6, None]])
        self.assertAlmostEqual(reply['run']['statevector'][0]['im'], 1)
        self.assertIn('const array[int[8], 2, 2] data', reply['qasm3'])
        self.assertEqual(json.loads(cli(reply['qasm3'], '--run', '--json').stdout)['outputs'], reply['run']['outputs'])
        failed = cli(source, '--input=data={{1,2}}', '--dump', check=False)
        self.assertIn('initializer does not match its shape', failed.stderr)

    def test_gate_duration_constraints_follow_inlined_and_lowered_gates(self):
        source = HEADER + """const duration pause = 5ns;
gate timed wire { delay[pause] wire; x wire; }
qubit[2] q; timed[25ns] q[0]; x[10ns] q[1];
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertIn('box[25ns]', result['qasm3'])
        self.assertIn('delay[pause]', result['qasm3'])
        self.assertIn('box[10ns]', result['qasm3'])
        self.assertEqual(result['run']['statevector'][0]['basis'], '11')
        self.assertIn('timing constraints', cli(source, '--dump2', check=False).stderr)
        self.assertIn('nonnegative duration', cli(HEADER + 'qubit q; x[-1ns] q;', check=False).stderr)

    def test_calibration_call_retains_its_timing_parameter(self):
        source = HEADER + """defcal rotary(angle theta) $0 { play(drive, wave); }
stretch length;
rotary(pi/4)[length] $0;
"""
        result = json.loads(cli(source, '--dump', '--json').stdout)
        self.assertIn('rotary(pi/4)[length] $0;', result['qasm3'])
        self.assertIn('requires its pulse backend', cli(source, '--run', check=False).stderr)

    def test_durationof_resolves_known_parallel_timing_and_barriers(self):
        source = HEADER + """qubit[3] q;
const duration elapsed = durationof({ delay[3ns] q[0]; x[5ns] q[1]; barrier q[0],q[1]; delay[2ns] q[0]; });
output duration physical; output duration samples; output duration unresolved;
physical = elapsed;
samples = durationof({ delay[2dt]; box[5dt] { h q[2]; } delay[1dt] q[2]; });
unresolved = durationof({ delay[3ns] q[0]; delay[1dt] q[1]; });
"""
        result = json.loads(cli(source, '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['outputs']['physical'], {'unit': 'ns', 'value': {'numerator': 7, 'denominator': 1}})
        self.assertEqual(result['run']['outputs']['samples'], {'unit': 'dt', 'value': {'numerator': 8, 'denominator': 1}})
        self.assertIsNone(result['run']['outputs']['unresolved'])
        self.assertEqual(result['gate-count'], {'lower': 0, 'upper': 0})
        self.assertEqual(result['run']['statevector'][0]['basis'], '000')

    def test_durationof_resolves_unconstrained_boxes_with_known_contents(self):
        source = HEADER + """qubit[3] q;
output duration elapsed; output duration unknown;
elapsed = durationof({
    delay[6ns] q[2];
    box { delay[3ns] q[0]; box { delay[5ns] q[1]; } }
    delay[2ns] q[0];
});
unknown = durationof({ box { delay[4ns] q[0]; h q[0]; } });
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs']['elapsed'], {'unit': 'ns', 'value': {'numerator': 7, 'denominator': 1}})
        self.assertIsNone(result['outputs']['unknown'])
        self.assertEqual(result['statevector'][0]['basis'], '000')

    def test_openqasm_3_2_nop_marks_wires_for_box_boundaries(self):
        prefix = """OPENQASM 3.2; include "stdgates.inc";
gate spectator wire { nop wire; }
qubit[2] q;
"""
        timing = """output duration elapsed; output duration inside;
elapsed = durationof({
    delay[4ns] q[1]; box { delay[3ns] q[0]; spectator q[1]; } delay[2ns] q[0];
});
inside = durationof({ box { delay[4ns] q[1]; nop q[0], q[1]; delay[3ns] q[0]; } });
"""
        report = json.loads(cli(prefix + timing, '--run', '--dump', '--json').stdout)
        self.assertTrue(report['qasm3'].startswith('OPENQASM 3.2;'))
        self.assertEqual(report['run']['outputs'], {
            'elapsed': {'unit': 'ns', 'value': {'numerator': 9, 'denominator': 1}},
            'inside': {'unit': 'ns', 'value': {'numerator': 4, 'denominator': 1}},
        })
        logical = 'h q[1]; h q[1]; box { x q[0]; spectator q[1]; } z q[0];'
        self.assertEqual(json.loads(cli(prefix + logical, '--cost', '--json').stdout)['depth'], 4)
        headerless = 'include "stdgates.inc"; qubit[2] q; x q[0]; z q[0]; nop q; h q[1];'
        report = json.loads(cli(headerless, '--dump', '--cost', '--json').stdout)
        self.assertTrue(report['qasm3'].startswith('OPENQASM 3.2;'))
        self.assertEqual(report['depth'], 2)

    def test_durationof_schedules_broadcast_gates_as_individual_lanes(self):
        source = HEADER + """qubit[2] q; output duration elapsed;
elapsed = durationof({ delay[5ns] q[0]; gphase(pi/4); x[3ns] q; delay[4ns] q[1]; });"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs']['elapsed'], {'unit': 'ns', 'value': {'numerator': 8, 'denominator': 1}})

    def test_logical_depth_schedules_through_mutable_timing_values(self):
        source = HEADER + """qubit[2] q; output duration elapsed;
duration wait = 2ns;
wait += 3ns;
elapsed = wait;
h q[0];
if (wait/1ns == 5) { x q[1]; } else { h q[0]; h q[0]; }
cx q[0], q[1];
"""
        report = json.loads(cli(source, '--run', '--cost', '--json').stdout)
        self.assertEqual(report['depth-bounds']['depth'], {'lower': 2, 'upper': 2})
        self.assertEqual(report['run']['outputs']['elapsed'],
                         {'unit': 'ns', 'value': {'numerator': 5, 'denominator': 1}})

    def test_durationof_resolves_local_constants_and_inlined_broadcast_aliases(self):
        source = HEADER + """gate tick w { delay[2ns] w; x[3ns] w; }
qubit[3] q;
const duration wait = 30ns;
output duration elapsed; output duration outside;
elapsed = durationof({
    const duration wait = 5ns;
    let selected = q[{2,0}];
    delay[wait] selected;
    tick selected;
    for int i in [0:2] { const duration tail = 2ns; delay[tail] q[i]; }
});
outside = wait;
"""
        result = json.loads(cli(source, '--cost', '--run', '--json').stdout)
        self.assertEqual(result['run']['outputs'], {
            'elapsed': {'unit': 'ns', 'value': {'numerator': 12, 'denominator': 1}},
            'outside': {'unit': 'ns', 'value': {'numerator': 30, 'denominator': 1}},
        })
        self.assertEqual(result['gate-count'], {'lower': 0, 'upper': 0})

    def test_durationof_solves_independent_local_stretches_exactly(self):
        source = HEADER + """qubit[2] q;
output duration elapsed;
elapsed = durationof({
    stretch leading; stretch trailing;
    delay[2*leading-9ns] q[0]; delay[leading-2ns] q[1];
    barrier q;
    delay[leading] q[0]; delay[trailing-3ns] q[1]; delay[trailing] q[1];
});
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'elapsed': {'unit': 'ns', 'value': {'numerator': 7, 'denominator': 1}},
        })

    def test_local_duration_aliases_and_fixed_stretch_intervals(self):
        source = HEADER + """qubit[2] q;
output duration elapsed; output duration fixed; output duration sampled;
elapsed = durationof({
    stretch wait; duration lead = 2*wait - 5ns; stretch tail = wait + 1ns;
    delay[lead] q[0]; barrier q; delay[tail] q[1];
});
fixed = durationof({
    stretch equal; duration leading = equal - 4dt; duration trailing = 4dt - equal;
    delay[leading] q[0]; delay[trailing] q[1]; delay[equal] q[0];
});
sampled = durationof({ duration t = 2dt + 0ns; delay[t] q[1]; });
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'elapsed': {'unit': 'ns', 'value': {'numerator': 7, 'denominator': 2}},
            'fixed': {'unit': 'dt', 'value': {'numerator': 4, 'denominator': 1}},
            'sampled': {'unit': 'dt', 'value': {'numerator': 2, 'denominator': 1}},
        })
        impossible = cli(source.replace('4dt - equal', '3dt - equal'), '--run', check=False)
        self.assertEqual(impossible.returncode, 2)
        self.assertIn('stretch constraints have no nonnegative schedule', impossible.stderr)

    def test_coupled_stretches_minimize_the_parallel_schedule(self):
        body = """stretch leading; stretch trailing;
    duration excess = leading + trailing - 7ns;
    delay[excess] q[2]; delay[leading] q[0]; delay[2*trailing] q[1];
    barrier q; delay[1ns] q[0];"""
        source = HEADER + f"""qubit[3] q; output duration coupled; output duration tradeoff;
coupled = durationof({{{body}}});
tradeoff = durationof({{
    stretch skew; delay[skew-2dt] q[0]; delay[8dt-skew] q[1];
}});
"""
        report = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(report['outputs'], {
            'coupled': {'unit': 'ns', 'value': {'numerator': 17, 'denominator': 3}},
            'tradeoff': {'unit': 'dt', 'value': {'numerator': 3, 'denominator': 1}},
        })
        short = cli(HEADER + f'qubit[3] q; box[5ns] {{ {body} }}', '--dump', check=False)
        self.assertEqual(short.returncode, 2)
        self.assertIn('box duration is shorter', short.stderr)
        impossible = cli(HEADER + """qubit[2] q;
output duration bad;
bad = durationof({
    stretch first; stretch second;
    delay[first+second-4ns] q[0]; delay[3ns-first-second] q[1];
});
""", '--run', check=False)
        self.assertEqual(impossible.returncode, 2)
        self.assertIn('stretch constraints have no nonnegative schedule', impossible.stderr)

    def test_timing_constraints_follow_nested_scopes_and_statically_selected_branches(self):
        source = HEADER + """qubit[3] q; output duration coupled; output duration shadowed; output duration counted;
coupled = durationof({
    stretch leading;
    {
        stretch trailing;
        delay[leading+trailing-7ns] q[2]; delay[2*trailing] q[1];
    }
    duration limit = 8ns;
    if (limit/1ns == 8) { delay[limit-leading] q[0]; }
    else { delay[100ns] q[0]; }
});
shadowed = durationof({
    {
        stretch wait;
        delay[wait-2ns] q[0];
        { stretch wait; delay[wait-5ns] q[1]; delay[wait] q[1]; }
        barrier q; delay[wait] q[0];
    }
});
counted = durationof({
    if (false) { stretch unused; delay[unused] q[0]; }
    for int i in [0:2] { delay[1ns] q[0]; }
});
"""
        report = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(report['outputs'], {
            'coupled': {'unit': 'ns', 'value': {'numerator': 1, 'denominator': 2}},
            'shadowed': {'unit': 'ns', 'value': {'numerator': 7, 'denominator': 1}},
            'counted': {'unit': 'ns', 'value': {'numerator': 3, 'denominator': 1}},
        })

    def test_stretch_scheduling_tracks_each_occurrence_in_counted_loops(self):
        source = HEADER + """qubit[2] q; output duration shared; output duration local;
shared = durationof({
    stretch common;
    for int i in [1:2] {
        delay[common-i*1ns] q[0]; delay[6ns-i*common] q[1];
    }
});
local = durationof({
    for int i in [1:2] {
        stretch wait;
        delay[wait-i*3ns] q[0]; delay[wait/2] q[1];
        barrier q;
    }
});
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'shared': {'unit': 'ns', 'value': {'numerator': 3, 'denominator': 1}},
            'local': {'unit': 'ns', 'value': {'numerator': 9, 'denominator': 2}},
        })

    def test_stretch_scheduling_applies_nested_box_duration_constraints(self):
        source = HEADER + """qubit[3] q;
output duration natural; output duration pinned; output duration variable; output duration looped;
natural = durationof({
    stretch wait;
    box { box { delay[wait] q[0]; } }
    delay[5ns-wait] q[1];
});
pinned = durationof({
    stretch wait;
    box[4ns] { delay[wait] q[0]; delay[2ns] q[0]; }
    delay[7ns-wait] q[1];
    box[2ns] { h q[2]; }
});
variable = durationof({
    stretch wait;
    box[wait+1ns] { delay[3ns] q[0]; }
    delay[5ns-wait] q[1];
});
looped = durationof({
    stretch wait;
    for int i in [1:2] {
        box[(i+1)*1ns] { delay[wait] q[0]; delay[1ns] q[0]; }
    }
    delay[8ns-wait] q[1];
});
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'natural': {'unit': 'ns', 'value': {'numerator': 5, 'denominator': 2}},
            'pinned': {'unit': 'ns', 'value': {'numerator': 5, 'denominator': 1}},
            'variable': {'unit': 'ns', 'value': {'numerator': 3, 'denominator': 1}},
            'looped': {'unit': 'ns', 'value': {'numerator': 7, 'denominator': 1}},
        })
        impossible = cli(HEADER + """qubit[2] q; output duration bad;
bad = durationof({
    stretch wait; box[5ns] { delay[wait] q[0]; delay[5ns] q[0]; }
    delay[wait-1ns] q[1];
});
""", '--run', check=False)
        self.assertEqual(impossible.returncode, 2)
        self.assertIn('stretch constraints have no nonnegative schedule', impossible.stderr)

    def test_fixed_box_rejects_an_explicit_schedule_that_cannot_fit(self):
        body = 'delay[6ns] q[0]; delay[7ns] q[1]; barrier q; delay[2ns] q[0];'
        for bound, succeeds in [('9ns', True), ('8ns', False), ('8dt', True), ('0dt', False)]:
            with self.subTest(bound=bound):
                result = cli(HEADER + f'qubit[2] q; box[{bound}] {{ {body} }}', '--dump', check=False)
                self.assertEqual(result.returncode == 0, succeeds)
                if not succeeds:
                    self.assertIn('box duration is shorter', result.stderr)
        nested = cli(HEADER + 'qubit q; box[8ns] { box[9ns] { h q; } }', check=False)
        self.assertIn('box duration is shorter', nested.stderr)
        unresolved = cli(HEADER + 'qubit q; stretch wait; box[8ns] { h q; delay[wait] q; }', '--dump')
        self.assertIn('box[8ns]', unresolved.stdout)

    def test_global_stretches_resolve_when_the_circuit_timing_is_known(self):
        source = HEADER + """qubit[2] q; output duration chosen;
stretch wait; duration leading = wait-2ns;
delay[leading] q[0]; delay[8ns-wait] q[1];
chosen = wait;
"""
        report = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertIn('const duration wait = 5ns;', report['qasm3'])
        self.assertEqual(report['run']['outputs']['chosen'],
                         {'unit': 'ns', 'value': {'numerator': 5, 'denominator': 1}})
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])
        impossible = cli(HEADER + """qubit[2] q; stretch wait;
box[5ns] { delay[wait] q[0]; delay[5ns] q[0]; } delay[wait-1ns] q[1];
""", '--run', check=False)
        self.assertIn('stretch constraints have no nonnegative schedule', impossible.stderr)
        unknown = source.replace('delay[leading]', 'h q[0]; delay[leading]')
        report = json.loads(cli(unknown, '--run', '--dump', '--json').stdout)
        self.assertIn('stretch wait;', report['qasm3'])
        self.assertIsNone(report['run']['outputs']['chosen'])

    def test_durationof_evaluates_counted_loops_and_static_guards(self):
        source = HEADER + """qubit[3] q;
output duration elapsed; output duration unresolved;
elapsed = durationof({
    for int i in [0:2] {
        delay[durationof({ delay[(i+1)*1ns] q[i]; })] q[i];
        if (i == 2) delay[4ns] q[i];
    }
    barrier q;
    for int i in [3:2] { delay[1s] q[0]; }
    while (false) { delay[1s] q[0]; }
    delay[2ns] q[0];
});
unresolved = durationof({ for int i in [0:1000000000] { delay[1ns] q[0]; } });
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'elapsed': {'unit': 'ns', 'value': {'numerator': 9, 'denominator': 1}},
            'unresolved': None,
        })

    def test_timing_selects_known_switch_arms_including_stretch_scopes(self):
        source = HEADER + """qubit[2] q; output duration elapsed; output duration empty;
elapsed = durationof({
    for int i in [0:2] {
        switch (i) {
            case 0, 1 { delay[(i+1)*1ns] q[0]; }
            default {
                stretch wait;
                delay[wait-1ns] q[0]; delay[7ns-wait] q[1];
            }
        }
    }
});
empty = durationof({ switch (2) { case 1 { delay[1s] q[0]; } } });
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'elapsed': {'unit': 'ns', 'value': {'numerator': 9, 'denominator': 2}},
            'empty': {'unit': 'ns', 'value': {'numerator': 0, 'denominator': 1}},
        })
        duplicate = cli(source.replace('case 0, 1', 'case 0, 0'), '--run', check=False)
        self.assertIn('duplicate switch case value', duplicate.stderr)

    def test_fez_durationof_reads_calibrated_gate_reset_and_measurement_lengths(self):
        if 'FakeFez routing: available' not in cli('', '--help').stdout:
            self.skipTest('FakeFez submodule build is disabled')
        source = HEADER + """qubit q;
const duration native_time = durationof({ x q; sx q; rz(pi/2) q; reset q; measure q; });
output duration elapsed; output duration physical_x;
elapsed = native_time;
physical_x = durationof({ x $0; });
"""
        result = json.loads(cli(source, '--fez', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['outputs']['elapsed'],
                         {'unit': 'ns', 'value': {'numerator': 3192, 'denominator': 1}})
        self.assertEqual(result['run']['outputs']['physical_x'],
                         {'unit': 'ns', 'value': {'numerator': 24, 'denominator': 1}})
        self.assertEqual(result['gate-count'], {'lower': 0, 'upper': 0})

    def test_fez_timing_can_mix_sample_ticks_with_nanoseconds(self):
        if 'FakeFez routing: available' not in cli('', '--help').stdout:
            self.skipTest('FakeFez submodule build is disabled')
        source = HEADER + """qubit q;
const duration extra = 3dt + 5ns;
output duration mixed; output duration fixed_ticks; output duration sum;
mixed = durationof({ delay[4dt] q; x q; delay[extra] q; });
fixed_ticks = durationof({ delay[2dt] q; });
sum = 3dt; sum += 5ns;
"""
        result = json.loads(cli(source, '--fez', '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {
            'mixed': {'unit': 'ns', 'value': {'numerator': 57, 'denominator': 1}},
            'fixed_ticks': {'unit': 'dt', 'value': {'numerator': 2, 'denominator': 1}},
            'sum': {'unit': 'ns', 'value': {'numerator': 17, 'denominator': 1}},
        })

    def test_fez_durationof_schedules_rebased_operations_on_their_actual_wires(self):
        if 'FakeFez routing: available' not in cli('', '--help').stdout:
            self.skipTest('FakeFez submodule build is disabled')
        source = HEADER + """qubit[3] q;
output duration nearest; output duration routed; output duration broadcast;
nearest = durationof({ h q[0]; cx q[0],q[1]; });
routed = durationof({ cx q[0],q[2]; });
broadcast = durationof({ delay[8ns] q[0]; h q; delay[7ns] q[1]; });
"""
        result = json.loads(cli(source, '--fez', '--run', '--json').stdout)['outputs']
        self.assertEqual(result['nearest'], {'unit': 'ns', 'value': {'numerator': 132, 'denominator': 1}})
        self.assertEqual(result['routed']['unit'], 'ns')
        self.assertEqual(result['routed']['value']['denominator'], 1)
        self.assertGreater(result['routed']['value']['numerator'], 132)
        self.assertEqual(result['broadcast'], {'unit': 'ns', 'value': {'numerator': 32, 'denominator': 1}})

    def test_independent_mcx_lowering(self):
        wires = ' q[0],q[1],q[2],q[3];'
        for spelling in ('ctrl(3) @ x', 'ctrl(2) @ cx', 'ctrl @ ccx', 'mcx', 'negctrl @ ctrl(2) @ x'):
            src = HEADER + 'qubit[4] q; ' + spelling + wires
            with self.subTest(gate=spelling):
                out = cli(src, '--lower-mcx', '--dump').stdout
                self.assertEqual(out.count('ccx '), 3)
                for token in ('measure ', 'reset ', 'ctrl', 'mcx ', 'tdg ', 'h '):
                    self.assertNotIn(token, out)
                self.assertIn('--width', cli(src, '--lower-mcx', '--width=4', check=False).stderr)
                rebased = cli(src, '--lower-mcx', '--cx-u', '--dump').stdout
                self.assertIn('cx ', rebased)
                self.assertNotIn('ccx ', rebased)
        src = HEADER + 'gate mcx a,b,c,d { x d; } qubit[4] q; mcx' + wires
        self.assertIn('x q[3];', cli(src, '--lower-mcx', '--dump').stdout)
        src = HEADER + 'qubit[5] q; mcx' + wires
        clean = cli(src, '--lower-mcx', '--width=5', '--input-width=4', '--dump').stdout
        dirty = cli(src, '--lower-mcx', '--width=5', '--dump').stdout
        self.assertEqual((clean.count('ccx '), dirty.count('ccx ')), (3, 4))
        self.assertNotIn('scratch', clean + dirty)
        live = HEADER + 'qubit[5] q; h q[4]; mcx' + wires + ' h q[4];'
        out = cli(live, '--lower-mcx', '--width=5', '--use-mbu', '--dump').stdout
        self.assertEqual(out.count('ccx '), 4)
        self.assertNotIn('measure ', out)
        for flag in ('--use-mbu', '--lower-mcx'):
            self.assertIn('takes no value', cli(src, flag + '=0', check=False).stderr)

    def test_mbu_opt_in_and_width(self):
        def check(body, flags, expected):
            report = json.loads(cli(HEADER + body, '--json', '--dump', '--cost', *flags).stdout)
            self.assertEqual((report['width'], report['t-count']['upper'], report['measurements']['upper']), expected)
            self.assertEqual(report['resets']['upper'], expected[2])
            self.assertEqual(report['clbits'], int(expected[2] > 0))
            self.assertEqual(report['qasm3'].count(' = measure '), expected[2])
        gate = 'qubit[3] q; ccx q[0],q[1],q[2];'
        for backend in ('--clifford-t', '--clifford-t-ext', '--clifford-st', '--clifford-st-ext'):
            check(gate, [backend, '--width=4'], (3, 7, 0))
            check(gate, [backend, '--use-mbu'], (4, 4, 1))
            check(gate, [backend, '--use-mbu', '--width=3'], (3, 7, 0))
        mcx = 'qubit[5] q; ctrl(4) @ x q[0],q[1],q[2],q[3],q[4];'
        check(mcx, ['--clifford-t', '--lower-mcx'], (6, 23, 0))
        check(mcx, ['--clifford-t', '--use-mbu'], (6, 19, 1))
        check(mcx, ['--clifford-t', '--use-mbu', '--width=7'], (7, 15, 2))
        check(mcx, ['--clifford-t', '--use-mbu', '--width=8'], (8, 12, 3))
        out = cli(HEADER + mcx, '--lower-mcx', '--use-mbu', '--dump').stdout
        self.assertEqual((out.count('ccx '), out.count('measure ')), (4, 1))
        self.assertNotIn('tdg ', out)

    def test_mbu_bit_is_private_and_hygienic(self):
        src = HEADER + """qubit[3] q; bit __qasmviz_mbu;
x q[1]; ccx q[0],q[1],q[2]; __qasmviz_mbu = measure q[1];"""
        report = json.loads(cli(src, '--json', '--use-mbu', '--run', '--cost', '--dump').stdout)
        self.assertEqual(report['clbits'], 2)
        self.assertEqual(report['run']['clbits'], '1')
        self.assertIn('bit __qasmviz__mbu;', report['qasm3'])
        shots = json.loads(cli(src, '--json', '--use-mbu', '--shots=32', '--seed=1').stdout)
        self.assertEqual(shots['counts'], {'1': 32})

    def test_control_sharing_and_stopping_points(self):
        def cost(body, *flags):
            src = HEADER + 'qubit[6] q; ' + body
            r = json.loads(cli(src, '--clifford-t', '--json', *flags).stdout)
            return r['t-count']['upper'], r['measurements']['upper']
        pair = 'ccx q[0],q[1],q[5]; {} ccx q[1],q[0],q[5];'
        use = 't q[0]; cx q[5],q[2];'
        self.assertEqual(cost(pair.format(use)), (9, 0))
        self.assertEqual(cost(pair.format(use), '--use-mbu'), (9, 0))
        for option in ('--input-width=5', '--output-width=5'):
            self.assertEqual(cost(pair.format(use), '--use-mbu', option), (5, 1))
        self.assertEqual(cost('reset q[5];' + pair.format(use), '--use-mbu'), (5, 1))
        for fence in ('barrier q;', 'h q[0];', 'x q[5];', 'if (true) { z q[3]; }'):
            self.assertEqual(cost(pair.format(fence)), (14, 0))
        self.assertEqual(cost(pair.format('x q[4];')), (0, 0))
        gap = 'ccx q[0],q[1],q[2]; {} ccx q[1],q[0],q[3];'
        self.assertEqual(cost(gap.format('h q[2]; cx q[0],q[4];')), (7, 0))
        self.assertEqual(cost(gap.format('h q[3];')), (14, 0))
        self.assertEqual(cost('ccx q[0],q[1],q[2]; ccx q[0],q[3],q[2];'), (7, 0))
        self.assertEqual(cost('ccx q[0],q[1],q[2]; negctrl @ cx q[1],q[0],q[2];'), (0, 0))
        self.assertEqual(cost('ctrl(2) @ y q[0],q[1],q[2]; ctrl(2) @ z q[1],q[0],q[3];'), (7, 0))
        overlap = 'ctrl(3) @ x q[0],q[1],q[2],q[3]; {} ctrl(3) @ x q[4],q[1],q[0],q[5];'
        self.assertEqual(cost(overlap.format('h q[2];'), '--width=7'), (22, 0))
        # A write to the common control forces two separate ladders.
        changed = HEADER + 'qubit[6] q; ' + overlap.format('h q[0];')
        self.assertEqual(cli(changed, '--lower-mcx', '--dump').stdout.count('ccx '), 6)
        self.assertEqual(cost(overlap.format('barrier q;'), '--width=7'), (30, 0))
        self.assertEqual(cost(overlap.format('h q[2];'), '--use-mbu'), (18, 1))
        self.assertEqual(cost(overlap.format('h q[2];'), '--use-mbu', '--width=8'), (12, 3))

    def test_toffoli_depth_and_parallel_conjunctions(self):
        def cost(k, *args):
            wires = ','.join(f'q[{i}]' for i in range(k+1))
            source = HEADER + f'qubit[{k+1}] q; ctrl({k}) @ x {wires};'
            return json.loads(cli(source, '--clifford-t', '--json', *args).stdout)
        ccx = cost(2)
        self.assertEqual((ccx['t-count']['upper'], ccx['t-depth']), (7, 3))
        for k in range(3, 11):
            with self.subTest(controls=k):
                one = cost(k, '--width=' + str(k+2))
                many = cost(k, '--width=' + str(2*k-1))
                self.assertEqual(one['width'], k+2)
                self.assertEqual(many['width'], 2*k-1)
                self.assertEqual(one['t-count']['upper'], 8*k-9)
                self.assertEqual(many['t-count'], one['t-count'])
                if k >= 4:
                    self.assertLess(many['t-depth'], one['t-depth'])

    def test_phase_flag_scale_and_depth(self):
        def cost(body, *flags):
            return json.loads(cli(HEADER + body, '--json', *flags).stdout)
        src = 'qubit[2] q; cp(0.7853981633974483) q[0],q[1];'
        for target in ('--clifford-t', '--clifford-t-ext'):
            for width, mbu, count, depth in ((3, False, 9, 5), (3, True, 5, 3),
                                              (4, False, 9, 3), (4, True, 5, 2)):
                flags = [target, f'--width={width}'] + (['--use-mbu'] if mbu else [])
                with self.subTest(flags=flags):
                    r = cost(src, *flags)
                    self.assertEqual((r['width'], r['t-count']['upper'], r['t-depth']), (width, count, depth))
                    self.assertEqual(r['measurements']['upper'], int(mbu))
        for target in ('--clifford-st', '--clifford-st-ext'):
            r = cost(src, target, '--width=4')
            self.assertEqual((r['width'], r['st-count']['upper']), (2, 3))
            r = cost(src, target, '--use-mbu')
            self.assertEqual((r['width'], r['weighted-t-count']['upper']), (3, 5))
        for opt in ('--input-width=1', '--output-width=1'):
            self.assertEqual(cost(src, '--clifford-t', opt)['t-count']['upper'], 0)
        for phase in ('cp(-pi/4)', 'cp(3*pi/4)', 'cp(-tau/8)', 'cphase(-0.7853981633974483)',
                      'cu1(pi/4)', 'ctrl @ phase(π/4)', 'negctrl @ u1(3*π/4)', 'inv @ cp(pi/4)',
                      'ctrl(2) @ gphase(pi/4)'):
            body = f'qubit[2] q; {phase} q[0],q[1];'
            self.assertEqual(cost(body, '--clifford-t', '--width=3')['t-count']['upper'], 9)
        for body in ('const float theta=pi/4; qubit[2] q; cp(theta) q[0],q[1];',
                     'gate f(theta) a,b { cp(theta) a,b; } qubit[2] q; f(pi/4) q[0],q[1];'):
            self.assertEqual(cost(body, '--clifford-t', '--width=3')['t-count']['upper'], 9)
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            for body, flags in ((src, ['--width=2']), (src, ['--width=3', '--opt=0']),
                                (src.replace('4483', '4482'), ['--width=3'])):
                r = cli(HEADER + body, '--clifford-t', *flags, check=False)
                self.assertIn('approximate synthesis', r.stderr)

    def test_phase_fusion_and_broadcast(self):
        def cost(src, *flags):
            return json.loads(cli(HEADER + src, '--clifford-t', '--json', *flags).stdout)
        cp = 'qubit[2] q; cp(pi/4) q[0],q[1];'
        for gate, count in (('ctrl @ tdg', 0), ('cp(-0.7853981633974483)', 0), ('cp(pi/4)', 3)):
            r = cost(cp + ' z q[1]; ' + gate + ' q[1],q[0];', '--use-mbu')
            self.assertEqual((r['width'], r['t-count']['upper'], r['measurements']['upper']), (2, count, 0))
        r = cost(cp.replace('pi/4', 'pi/3') + 'cp(pi/6) q[1],q[0];')
        self.assertEqual((r['width'], r['t-count']['upper']), (2, 3))
        for boundary in ('barrier q;', 'x q[1];'):
            self.assertEqual(cost(cp + boundary + 'cp(-pi/4) q[1],q[0];',
                                  '--use-mbu')['measurements']['upper'], 2)
        for gate in ('cp(pi/4)', 'negctrl @ p(-pi/4)', 'ctrl @ t'):
            r = cost(f'qubit[2] a; qubit[2] b; {gate} a,b;', '--use-mbu')
            self.assertEqual((r['width'], r['measurements']['upper'], r['clbits']), (5, 2, 1))
        bad = HEADER + 'qubit[2] q; let a=q[0]; cp(pi/4) a,q[0];'
        self.assertIn('overlapping', cli(bad, '--clifford-t', '--width=4', check=False).stderr)

    def test_exact_controlled_rotations_and_phases(self):
        for target in ('--clifford-t', '--clifford-t-ext'):
            for gate, n, width, count in (
                    ('ctrl @ t', 2, 3, 9), ('negctrl @ tdg', 2, 3, 9),
                    ('cp(pi/4)', 2, 3, 9), ('ctrl(2) @ t', 3, 5, 17),
                    ('ctrl(2) @ p(pi)', 3, 4, 7), ('ctrl(2) @ rz(pi/2)', 3, 3, 10),
                    ('ctrl(3) @ ry(pi/2)', 4, 4, 18), ('ctrl(4) @ rx(pi/2)', 5, 5, 42)):
                with self.subTest(gate=gate, target=target):
                    wires = ','.join(f'q[{i}]' for i in range(n))
                    source = HEADER + f'qubit[{n}] q; {gate} {wires};'
                    report = json.loads(cli(source, target, f'--width={width}', '--json').stdout)
                    self.assertEqual(report['t-count']['upper'], count)
        source = HEADER + 'qubit[2] q; ctrl @ t q[0],q[1];'
        report = json.loads(cli(source, '--clifford-st', '--width=3', '--json').stdout)
        self.assertEqual((report['width'], report['st-count']['upper']), (2, 3))

    def test_conservative_logical_widths(self):
        def cost(body, *opts):
            src = HEADER + 'qubit[5] q; ' + body
            report = json.loads(cli(src, '--clifford-t', '--json', *opts).stdout)
            self.assertEqual(report['width'], 5)
            return report['t-count']['upper']
        gate = 'ctrl(3) @ x q[0],q[1],q[2],q[3];'
        entry, exit_ = '--input-width=4', '--output-width=4'
        self.assertEqual(cost(gate), 22)  # arbitrary spectator
        self.assertEqual(cost(gate, entry), 15)
        self.assertEqual(cost(gate, '--input-width', '3'), 11)
        self.assertEqual(cost(gate, '--input-width=2'), 0)
        self.assertEqual(cost('x q[2]; ' + gate, '--input-width=2'), 11)
        self.assertEqual(cost('ccx q[4],q[1],q[2];', exit_), 0)
        self.assertEqual(cost(gate + 'x q[4];', entry), 15)
        self.assertEqual(cost('x q[4];' + gate, entry), 22)
        self.assertEqual(cost('reset q[4];' + gate, exit_), 15)
        self.assertEqual(cost(gate + 'reset q[4];', exit_), 22)
        self.assertEqual(cost('if (true) { ' + gate + ' }', entry), 15)
        pair = 'ccx q[0],q[1],q[4]; cx q[4],q[2]; ccx q[0],q[1],q[4];'
        self.assertEqual(cost(pair, entry, exit_), 8)
        self.assertEqual(cost(pair), 8)  # matched relative phases cancel even on a dirty target
        self.assertEqual(cost('ccx q[0],q[1],q[2]; ccx q[0],q[1],q[3];'), 7)
        self.assertEqual(cost('ccx q[0],q[1],q[2]; ccx q[0],q[1],q[3];', '--input-width=2'), 4)
        self.assertEqual(cost('ccx q[0],q[1],q[2]; barrier q; ccx q[0],q[1],q[3];'), 14)

    def test_boundary_contracts_with_constants_and_multiple_registers(self):
        source = HEADER + """const int n = 4; qubit[n] data; qubit target;
ctrl(4) @ x data[0], data[1], data[2], data[3], target;"""
        for flag in ('--input-width', '--output-width'):
            result = json.loads(cli(source, '--clifford-t', flag, '4', '--json').stdout)
            self.assertEqual((result['width'], result['t-count']['upper']), (5, 20))
        source = HEADER + 'qubit[2] q; if (true) { ctrl @ t q[0], q[1]; }'
        report = json.loads(cli(source, '--clifford-t', '--width=3', '--json').stdout)
        self.assertEqual(report['t-count']['upper'], 9)
        source = HEADER + 'qubit[2] q; cp(pi/8) q[0], q[1];'
        report = json.loads(cli(source, '--clifford-st', '--width=3', '--json').stdout)
        self.assertEqual(report['weighted-t-count']['upper'], 11)

    def test_logical_width_diagnostics_and_swap_inputs(self):
        source = HEADER + 'qubit[2] data; qubit spare; swap data[0],spare;'
        for option in ('--input-width', '--output-width'):
            for value in ('4', '-1', '0.5'):
                err = cli(source, '--clifford-t', option, value, '--width=8', check=False)
                self.assertEqual(err.returncode, 2)
                self.assertIn(option, err.stderr)
            self.assertIn(option, cli(source, option, '1', check=False).stderr)
        for flags, expected in (([], 3), (['--input-width=1'], 3), (['--input-width=0'], 0)):
            result = json.loads(cli(source, '--clifford-t', '--json', *flags).stdout)
            self.assertEqual(result['cx-count']['upper'], expected)

    def test_scratch_lifetimes_exclude_live_wires_and_aliases(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('GridSynth is disabled')
        gate = 'ctrl(3) @ x q[0],q[1],q[2],q[3];'
        for body in ('x q[4]; ' + gate + ' x q[4];', 'let aliasQ = q[4]; x aliasQ; ' + gate,
                     'if (true) { x q[4]; ' + gate + ' }',
                     'input int i; x q[i]; ' + gate + ' x q[i];'):
            source = HEADER + 'qubit[5] q; ' + body
            result = json.loads(cli(source, '--clifford-t', '--input-width=4', '--json').stdout)
            self.assertGreater(result['t-count']['upper'], 22)

    def test_width_budget_enables_exact_multi_control_with_clean_ancillas(self):
        source = HEADER + """qubit[5] q; bit b;
x q[0]; x q[1]; x q[2]; b = measure q[0];
if (b) { ctrl(3) @ x q[0],q[1],q[2],q[3]; }"""
        report = json.loads(cli(source, '--width=6', '--clifford-t', '--opt=0',
                                '--dump', '--run', '--cost', '--json').stdout)
        self.assertIn('qubit[1] __qasmviz_scratch;', report['qasm3'])
        self.assertEqual(report['width'], 6)
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 21})
        self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['111100'])
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout)['statevector'][0]['basis'], '111100')

    def test_nested_relative_includes_produce_self_contained_qasm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'library').mkdir()
            (root / 'params.inc').write_text('const float[64] theta = pi;')
            (root / 'library/gates.inc').write_text(
                'include "stdgates.inc"; include "../params.inc"; gate turn(a) wire { rx(a) wire; }')
            source = root / 'main.qasm'
            source.write_text(HEADER + 'include "library/gates.inc"; qubit q; turn(theta) q;')
            result = json.loads(cli('', '--clifford-t', '--dump', '--run', '--json', str(source)).stdout)
            self.assertEqual(result['qasm3'].count('include "stdgates.inc"'), 1)
            self.assertNotIn('gates.inc', result['qasm3'].replace('stdgates.inc', ''))
            self.assertEqual([state['basis'] for state in result['run']['statevector']], ['1'])
            self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])

            (root / 'params.inc').write_text('include "library/gates.inc";')
            failed = cli('', '--dump', str(source), check=False)
            self.assertIn('recursive include', failed.stderr)

    def test_include_directories_follow_local_files_and_keep_nested_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, sources = (root / name for name in ('first', 'second', 'sources'))
            for folder in (first, second, sources):
                folder.mkdir()
            (first / 'shared.inc').write_text('include "local.inc"; gate prepare a { flip a; }')
            (first / 'local.inc').write_text('gate flip a { x a; }')
            (second / 'shared.inc').write_text('gate prepare a { id a; }')
            source = HEADER + 'include "shared.inc"; qubit q; prepare q;'
            path = sources / 'main.qasm'
            path.write_text(source)
            flags = ('-I' + str(first), '--include-dir', str(second), '--run', '--json')
            result = json.loads(cli('', *flags, str(path)).stdout)
            self.assertEqual(result['statevector'][0]['basis'], '1')
            self.assertEqual(json.loads(cli(source, *flags).stdout), result)
            (sources / 'shared.inc').write_text('gate prepare a { z a; }')
            local = json.loads(cli('', *flags, str(path)).stdout)
            self.assertEqual(local['statevector'][0]['basis'], '0')

    def test_integer_feedback_is_preserved_while_quantum_ops_are_lowered(self):
        source = (ROOT / 'tests/conformance/classical-dataflow.qasm').read_text()
        out = json.loads(cli(source, '--clifford-t', '--json', '--dump', '--cost').stdout)
        for statement in ('int[64] v1;', 'm1 = measure q[0];', 'v1 = v0;', 'if (2 < v1)'):
            self.assertIn(statement, out['qasm3'])
        self.assertEqual(out['measurements'], {'lower': 1, 'upper': 2})
        self.assertEqual(out['resets'], {'lower': 1, 'upper': 2})
        self.assertEqual(set(out['gate-counts']), {'h', 's'})
        self.assertEqual(out['t-count'], {'lower': 0, 'upper': 0})
        self.assertEqual(json.loads(cli(out['qasm3'], '--json').stdout)['gate-count'], out['gate-count'])

    def test_exact_expectations_follow_classical_state_across_nested_branches(self):
        source = (ROOT / 'tests/conformance/classical-dataflow.qasm').read_text()
        costs = json.loads(cli(source, '--json').stdout)
        self.assertEqual(costs['expected-counts']['gate-count'], {'numerator': 5, 'denominator': 2})
        self.assertEqual(costs['expected-depths']['depth'], {'numerator': 11, 'denominator': 2})
        text = cli(source, '--cost').stdout
        self.assertIn('E[depth]: 5 + 1/2', text)
        self.assertIn('Expectations start with all qubits in |0⟩.', text)

    def test_irrational_probabilities_keep_fixed_metrics_and_bounds(self):
        source = HEADER + 'qubit q; bit b; h q; t q; h q; b=measure q; if(b) t q;'
        report = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(report['expected-counts']['status'], 'partial')
        self.assertIsNone(report['expected-counts']['t-count'])
        self.assertEqual(report['expected-counts']['measurements'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['t-count'], {'lower': 1, 'upper': 2})
        self.assertIn('t-count: 1..2', cli(source, '--clifford-t', '--cost').stdout)

    def test_irrational_outcomes_can_have_a_rational_aggregate(self):
        src = HEADER + 'qubit q; bit b; h q; t q; h q; b=measure q; if(b) t q; else tdg q;'
        report = json.loads(cli(src, '--clifford-t', '--json').stdout)
        expected = report['expected-counts']
        self.assertEqual(expected['t-count'], {'numerator': 2, 'denominator': 1})
        self.assertIsNone(expected['gate-counts']['tdg'])

    def test_partially_written_register_bits_can_drive_feedback(self):
        src = HEADER + 'qubit[2] q; bit[6] b; h q[0]; b[5]=measure q[0]; if(b[5]) t q[1];'
        expected = json.loads(cli(src, '--json').stdout)['expected-counts']
        self.assertEqual(expected['t-count'], {'numerator': 1, 'denominator': 2})
        src = src.replace('if(b[5])', 'if(b == 32)')
        self.assertNotIn('expected-counts', json.loads(cli(src, '--json').stdout))

    def test_single_statement_branches_keep_the_entire_decomposition(self):
        src = HEADER + 'qubit q; bit b; if (b) x q; else id q;'
        lowered = cli(src, '--clifford-t', '--dump').stdout
        self.assertIn('if (b) {\nh q;\ns q;\ns q;\nh q;\n} else {\n}', lowered)
        self.assertEqual(json.loads(cli(lowered, '--json').stdout)['gate-count'], {'lower': 0, 'upper': 4})

    def test_controlled_global_phase_keeps_its_scalar_phase(self):
        src = HEADER + 'qubit q; negctrl @ gphase(pi/4) q;'
        lowered = cli(src, '--clifford-t', '--dump').stdout
        self.assertIn('gphase(pi / 4);', lowered)
        self.assertIn('tdg q;', lowered)

    def test_live_bit_selects_the_gate_angle_and_wire(self):
        src = HEADER + 'qubit[2] q; bit b; rx(pi/4+int(b)*pi/4) q[int(b)];'
        lowered = cli(src, '--clifford-t', '--dump').stdout
        on, off = lowered.split('if (b) {')[1].split('else')
        self.assertIn('s q[1];', on)
        self.assertIn('t q[0];', off)
        self.assertNotIn('q[0]', on)
        self.assertNotIn('q[1]', off)

    def test_runtime_controls_use_the_current_bit_and_preserve_operand_order(self):
        source = (ROOT / 'tests/conformance/runtime-angle-and-address.qasm').read_text()
        lowered = cli(source, '--clifford-t', '--dump').stdout
        self.assertIn('if (direction) {\ncx q[1], q[0];\n} else {\ncx q[0], q[1];\n}', lowered)
        self.assertIn('if (result) {\nt q[2];', lowered)

    def test_raw_cost_checks_broadcasts_without_expanding_the_register(self):
        source = HEADER + 'qubit[10000000] q; t q;'
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['t-count'], {'lower': 10000000, 'upper': 10000000})

    def test_quantum_aliases_and_slices_keep_wire_order_and_scope(self):
        source = HEADER + """qubit[6] q; bit[2] c;
let even = q[0:2:4];
let reverse = even[-1:-1:0];
let pair = reverse[2] ++ reverse[0];
{ let pair = q[{1, 5}]; x pair; }
x pair[1];
c = measure q[{4, 0}];
reset pair[1];
if (c == 1) { cx q[{1, 5}], q[{2, 3}]; }"""
        result = json.loads(cli(source, '--clifford-t', '--dump', '--dump2', '--run', '--cost', '--json').stdout)
        self.assertIn('cx q[5], q[3];', result['qasm3'])
        self.assertEqual(result['run']['clbits'], '10')
        self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['011101'])
        for name in ('qasm2', 'qasm3'):
            replay = json.loads(cli(result[name], '--run', '--json').stdout)
            self.assertEqual(replay, result['run'])

    def test_sliced_operands_validate_every_broadcast_pair(self):
        for statements, message in (
            ('let same = q[0:2] ++ q[2];', 'overlapping quantum alias'),
            ('cx q[{0, 1}], q[{2, 1}];', 'overlapping gate operands'),
            ('x q[1:0:3];', 'nonzero'),
            ('x q[3:1];', 'empty'),
            ('x q[{4}];', 'out of range'),
        ):
            with self.subTest(statements=statements):
                self.assertIn(message, cli(HEADER + 'qubit[4] q; ' + statements, check=False).stderr)

    def test_bit_slices_preserve_measurement_and_assignment_order(self):
        prepare = HEADER + """qubit[3] q; bit[4] m;
x q[0];
m[{3,1}] = measure q[{0,1}];"""
        source = prepare + """
uint[8] packed = 15;
packed[4:7] = "1010";
if (m[{1,3}] == "10" && packed == 175) { x q[2]; }
m[0:2:2] = "11";"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['clbits'], '1011')
        self.assertEqual([row['basis'] for row in result['run']['statevector']], ['101'])
        qasm2 = cli(prepare, '--dump2').stdout
        self.assertIn('measure q[0] -> c[3];', qasm2)
        self.assertIn('measure q[1] -> c[1];', qasm2)

    def test_runtime_index_sets_select_measurements_resets_and_broadcast_gates(self):
        source = HEADER + """qubit[6] q; bit[6] result;
x q[0]; bit selector = measure q[0]; int n = int(selector);
x q[{n,3}];
result[{n,4}] = measure q[{3,n}];
reset q[{3,n}];
if (result[1] && result[4]) {
    x q[{n+1,4}];
    cx q[{n+1,4}], q[{3,5}];
}
"""
        for flags in ([], ['--clifford-t']):
            report = json.loads(cli(source, *flags, '--run', '--dump', '--cost', '--json').stdout)
            self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['101111'])
            self.assertEqual(report['measurements'], {'lower': 3, 'upper': 3})
            self.assertEqual(report['resets'], {'lower': 2, 'upper': 2})
            self.assertIn('result[{n,4}] = measure q[{3,n}];', report['qasm3'])
        duplicate = HEADER + 'qubit[2] q; int n = 0; reset q[{0,n}];'
        self.assertIn('duplicate index', cli(duplicate, '--run', check=False).stderr)

    def test_variable_width_register_ranges_specialize_and_bound_counts(self):
        source = HEADER + """qubit[6] q; bit[4] result;
x q[0]; bit select = measure q[0]; int n = int(select) + 1;
x q[1:n];
result[0:n-1] = measure q[1:n];
reset q[1:n];
if (result[0] && result[1]) { x q[3]; }
"""
        for flags in ([], ['--clifford-t']):
            result = json.loads(cli(source, *flags, '--run', '--cost', '--dump', '--json').stdout)
            self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['100100'])
            self.assertEqual(result['measurements'], {'lower': 2, 'upper': 5})
            self.assertEqual(result['resets'], {'lower': 1, 'upper': 6})
            self.assertIn('result[0:n-1] = measure q[1:n];', result['qasm3'])
        unbound = HEADER + 'input int n; qubit[5] q; t q[0:n];'
        self.assertEqual(json.loads(cli(unbound, '--json').stdout)['t-count'], {'lower': 1, 'upper': 5})
        self.assertEqual(json.loads(cli(unbound, '--input', 'n=2', '--json').stdout)['t-count'],
                         {'lower': 3, 'upper': 3})
        mismatch = HEADER + 'qubit[5] q; bit[2] b; int n=2; b=measure q[0:n];'
        self.assertIn('same width', cli(mismatch, '--run', check=False).stderr)

    def test_scalar_runtime_aliases_capture_their_wire_and_storage(self):
        source = HEADER + """qubit[4] q; bit[4] observed;
def flip(qubit wire) { x wire; }
x q[0]; bit b = measure q[0]; int i = int(b) + 1;
let selected = q[i]; let cell = observed[i]; let same = selected;
i = 3;
flip(same);
cell = measure selected;
if (observed[2] && !observed[3]) { x q[1]; }
"""
        for flags in ([], ['--clifford-t']):
            result = json.loads(cli(source, *flags, '--run', '--dump', '--json').stdout)
            self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['1110'])
            self.assertEqual(result['run']['clbits'], '00101')
            self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        standalone = HEADER + 'qubit[3] q; int i = 1; let wire = q[i]; i = 2; x wire;'
        report = json.loads(cli(standalone, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in report['statevector']], ['010'])

    def test_runtime_register_aliases_hold_their_index_sets_through_calls(self):
        source = HEADER + """gate prepare wire { x wire; }
def undo(qubit[2] pair, int at) { reset pair[at]; }
qubit[6] q; bit[6] flags; int a=2; int b=3;
let region = q[{a,b}]; let hits = flags[{a,b}]; let reversed = region[1:-1:0];
let last = region[-1];
a=0; b=1;
prepare region;
hits = measure region;
undo(reversed, 1);
if (flags[2] && flags[3]) { x last; }
"""
        for flags in ([], ['--clifford-t']):
            report = json.loads(cli(source, *flags, '--run', '--dump', '--json').stdout)
            self.assertEqual(report['run']['clbits'], '001100')
            self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['000000'])
            self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])

    def test_runtime_range_alias_snapshots_bounds_stride_and_scalar_projections(self):
        source = HEADER + """qubit[6] q;
int lo=1; int hi=4; int stride=2;
let selected = q[lo:stride:hi];
lo=0; hi=5; stride=1;
x selected;
int i=-1; let last = selected[i]; reset last;
output bit observed; observed = measure selected[0];
"""
        for flags in ([], ['--clifford-t']):
            result = json.loads(cli(source, *flags, '--run', '--dump', '--json').stdout)
            self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['010000'])
            self.assertEqual(result['run']['outputs'], {'observed': 1})
            self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])

    def test_classical_aliases_share_the_original_measurement_storage(self):
        preparation = HEADER + """qubit[3] q; bit[2] pair; bit separate;
let flags = pair[1] ++ separate;
let active = flags[0];
x q[0]; flags = measure q[0:1];"""
        source = preparation + """
separate = active;
if (flags == "11") { x q[2]; }
p(pi/4 * int(active)) q[1];
"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--cost', '--json').stdout)
        self.assertEqual(report['clbits'], 3)
        self.assertEqual(report['run']['clbits'], '011')
        self.assertEqual([row['basis'] for row in report['run']['statevector']], ['101'])
        self.assertIn('if (active)', report['qasm3'])
        qasm2 = cli(preparation, '--dump2').stdout
        self.assertIn('measure q[0] -> c[1];', qasm2)
        self.assertIn('measure q[1] -> c1[0];', qasm2)

    def test_sized_bit_arithmetic_in_measurement_feedback(self):
        program = HEADER + """qubit[2] q; bit m;
const bit[4] mask = "01_00";
uint[8] overflow = 0XfF; overflow += 1;
int[4] signed_bits = int[4](bit[4](uint[4](0o17)));
bit[4] word = "1001";
word <<= 1;
word |= mask;
word = rotl(word, -1);
x q[0]; m = measure q[0]; reset q[0];
if (m && int[4](word) == 3 && popcount(~word) == 2 && overflow == 0 && signed_bits == -1) {
    x q[1];
}"""
        out = json.loads(cli(program, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertEqual([state['basis'] for state in out['run']['statevector']], ['01'])
        self.assertEqual(out['run']['clbits'], '1' + '1100')
        self.assertEqual(out['expected-counts']['gate-count']['denominator'], 1)

    def test_numeric_literals_and_constant_functions_specialize_angles(self):
        source = HEADER + """qubit q;
const int wide = 0b0010 ** 3 ** 2;
const int precedence = -2 ** 2;
if (wide == 512 && precedence == -4 && mod(13, 5) == 3) {
    rx(4 * arctan(1.0)) q;
}"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertNotIn('rx(', result['qasm3'])
        self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['1'])
        bad = cli(HEADER + 'qubit[0b102] q;', check=False)
        self.assertIn('invalid digit in base 2', bad.stderr)

    def test_classical_pow_and_mod_keep_integer_float_and_complex_results(self):
        source = HEADER + """qubit q; x q;
output int remainder_value; output int power_value;
output float float_remainder; output complex complex_power;
remainder_value = mod(-7,3);
power_value = pow(3,4);
float_remainder = mod(5.5,2.0);
complex_power = pow(1im,2.0);
pow(2,3) + 1;
p(pow(2,1)*pi/4) q;
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual(result['outputs']['remainder_value'], -1)
        self.assertEqual(result['outputs']['power_value'], 81)
        self.assertAlmostEqual(result['outputs']['float_remainder'], 1.5)
        self.assertAlmostEqual(result['outputs']['complex_power']['re'], -1)
        self.assertAlmostEqual(result['outputs']['complex_power']['im'], 0)
        self.assertAlmostEqual(result['statevector'][0]['im'], 1)
        broadcast = HEADER + 'gate flip w { x w; } qubit[pow(2,3)] q; flip q;'
        result = json.loads(cli(broadcast, '--run', '--json').stdout)
        self.assertEqual(result['statevector'][0]['basis'], '11111111')

    def test_ieee_special_values_remain_distinct_from_unresolved_expressions(self):
        source = HEADER + """qubit q; x q;
float[32] big = 3.0e38;
float negative_zero = -0.0;
output float positive_inf; output float negative_inf; output float nan_value;
output bool result;
big *= 2.0;
positive_inf = big;
negative_inf = 1.0 / negative_zero;
nan_value = sqrt(-1.0);
result = nan_value != nan_value && positive_inf > 1.0 && negative_inf < 0.0;
if (result) { t q; }
"""
        report = json.loads(cli(source, '--run', '--cost', '--json').stdout)
        self.assertEqual(report['run']['outputs'], {
            'positive_inf': 'Infinity', 'negative_inf': '-Infinity', 'nan_value': 'NaN', 'result': True,
        })
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        bad = cli(HEADER + 'qubit q; rx(1.0/0.0) q;', '--clifford-t', '--dump', check=False)
        self.assertIn('finite value', bad.stderr)
        integer = cli(HEADER + 'int invalid = 1/0;', '--run', check=False)
        self.assertIn('division by zero', integer.stderr)

    def test_clifford_t_specialization_distinguishes_nan_infinity_and_signed_zeros(self):
        for first, second, quarters in ((0, 0, 0), (1, 0, 1), (0, 1, 3), (1, 1, 2)):
            with self.subTest(first=first, second=second):
                source = HEADER + f"""qubit[3] q; x q[2];
{'x q[0];' if first else ''} {'x q[1];' if second else ''}
bit m0 = measure q[0]; bit m1 = measure q[1];
float v = 0.0;
if (m0) {{ v = -0.0; }}
if (m1) {{ if (m0) {{ v = -1.0/0.0; }} else {{ v = sqrt(-1.0); }} }}
p((2*int(v<0.0)+int(1.0/v<0.0)+3*int(v!=v))*pi/4) q[2];
"""
                result = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--json').stdout)
                self.assertIn('v != v', result['qasm3'])
                self.assertIn('1.0/v < 0.0', result['qasm3'])
                replay = json.loads(cli(result['qasm3'], '--run', '--json').stdout)
                expected = [1+0j, complex(2**-0.5, 2**-0.5), 1j, complex(-2**-0.5, 2**-0.5)]
                for output in (result['run'], replay):
                    state, = output['statevector']
                    self.assertAlmostEqual(complex(state['re'], state['im']), expected[quarters])

    def test_floating_point_feedback_respects_storage_precision_and_expected_cost(self):
        source = HEADER + """qubit[2] q; bit b;
float[32] small = 16777216.0;
output float[64] score;
small += 1;
const float[64] root = sqrt(2.0);
h q[0]; b = measure q[0]; reset q[0];
score = 0.2 + 0.1;
if (b) { score *= 2; }
if (score > 0.5 && small == 16777216 && int(root) == 1 && int(pi) == 3) { t q[1]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        self.assertAlmostEqual(result['run']['outputs']['score'], 0.6 if result['run']['clbits'] == '1' else 0.3)

    def test_sized_angles_use_modular_bit_encodings_and_round_ties_to_even(self):
        source = HEADER + """qubit[2] q; output angle[4] phase_value;
const angle[4] quarter = angle[4]("0010");
const angle[4] tie = angle[4](3*pi/16);
p(quarter) q[0];
phase_value = 7*pi/8;
phase_value /= 2;
phase_value[3] = 1;
phase_value <<= 1;
if (bit[4](phase_value) == "0110" && -phase_value == 5*pi/4 && tie == quarter) { t q[1]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--cost', '--json').stdout)
        self.assertIn('t q[0];', result['qasm3'])
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 2, 'denominator': 1})
        self.assertAlmostEqual(result['run']['outputs']['phase_value'], 2.356194490192345)

    def test_arrays_of_bits_keep_element_widths_and_support_borrowed_updates(self):
        source = HEADER + """qubit q;
def edit(mutable array[bit[3], #dim=1] dst) { dst[0][1] = 1; dst[1][0:1] = "11"; }
array[bit[3],2] data = {"101", "010"};
output array[bit[3],2] packed;
output array[bit,2] flags;
packed = data; edit(packed);
flags = {packed[0][2], int(packed[1]) == 3};
if (flags[0] && flags[1]) { x q; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual(result['outputs']['packed'], ['111', '011'])
        self.assertEqual(result['outputs']['flags'], [1, 1])
        self.assertEqual(result['statevector'][0]['basis'], '1')

    def test_measurements_can_write_bit_array_elements_at_runtime_indices(self):
        source = HEADER + """qubit[3] q; x q[1];
bit pick = measure q[1];
output array[bit[2],2] recorded;
recorded[int(pick)] = measure q[0:1];
if (recorded[int(pick)][1]) { t q[2]; }
output array[bit,2] flags;
measure q[1] -> flags[1];
"""
        result = json.loads(cli(source, '--cost', '--run', '--json').stdout)
        self.assertEqual(result['run']['outputs']['recorded'], [None, '10'])
        self.assertEqual(result['run']['outputs']['flags'], [None, 1])
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 4, 'denominator': 1})
        self.assertIn('E[depth]: 4', cli(source, '--cost').stdout)
        invalid = cli(source.replace('bit[2],2', 'bit[3],2'), '--dump', check=False)
        self.assertIn('bit target of the same width', invalid.stderr)

    def test_partial_bit_array_readouts_allow_using_written_bits_before_the_whole_element(self):
        source = HEADER + """qubit[4] q; x q[1];
output array[bit[4],1] recorded;
recorded[0][2:-1:1] = measure q[{1,0}];
if (recorded[0][2]) { x q[3]; }
"""
        partial = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(partial['outputs']['recorded'], [None])
        self.assertEqual(partial['statevector'][0]['basis'], '0101')
        finished = source + 'recorded[0][0] = 1; recorded[0][3] = 0;'
        full = json.loads(cli(finished, '--run', '--json').stdout)
        self.assertEqual(full['outputs']['recorded'], ['0101'])
        self.assertEqual(full['statevector'], partial['statevector'])

    def test_measurement_into_bit_array_vectors_and_strided_rows(self):
        source = HEADER + """qubit[4] q; x q[1]; x q[3];
array[bit,4] captured = measure q;
bit pick = measure q[3];
output array[bit,2,4] rows;
rows[int(pick),3:-2:1] = measure q[{3,0}];
if (rows[int(pick),3] && !rows[int(pick),1] && captured[1]) { t q[1]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--cost', '--run', '--json').stdout)
        self.assertEqual(result['measurements'], {'lower': 7, 'upper': 7})
        self.assertEqual(result['run']['outputs']['rows'], [[None]*4, [None, 0, None, 1]])
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        wrong = source.replace('rows[int(pick),3:-2:1]', 'rows')
        self.assertIn('one-dimensional bit selection', cli(wrong, '--dump', check=False).stderr)
        fair = HEADER + 'qubit[2] q; h q[0]; array[bit,2] b = measure q; if (b[0]) { t q[1]; }'
        cost = json.loads(cli(fair, '--clifford-t', '--json').stdout)
        self.assertEqual(cost['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})

    def test_wide_bit_array_feedback_uses_streamed_expected_costs(self):
        source = HEADER + """qubit[64] q;
array[bit,32] samples = measure q[0:31];
array[bit,32] copied;
for int i in [0:31] { h q[i]; }
samples = measure q[0:31];
for int i in [0:31] {
    copied[i] = samples[i];
    if (copied[i]) { t q[32+i]; }
}
"""
        result = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 16, 'denominator': 1})
        self.assertEqual(result['mcm-count'], {'lower': 32, 'upper': 32})

    def test_measurements_can_write_integer_and_angle_bit_fields(self):
        source = HEADER + """qubit[4] q;
output angle[3] estimate; estimate = 0;
output array[int[4],1] records;
h q[0]; x q[1]; x q[3];
measure q[0] -> estimate[0];
records[0][0:3] = measure q;
p(estimate) q[1];
"""
        report = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        picked = int(report['run']['statevector'][0]['basis'][0])
        self.assertEqual(report['run']['outputs']['records'], [picked - 6])
        self.assertAlmostEqual(report['run']['outputs']['estimate'], picked * 0.7853981633974483)

        partial = HEADER + """qubit q; output angle[3] result;
x q; measure q -> result[1]; if (result[1]) x q;
"""
        out = json.loads(cli(partial, '--run', '--json').stdout)
        self.assertIsNone(out['outputs']['result'])
        self.assertEqual(out['statevector'][0]['basis'], '0')
        out = json.loads(cli(partial + 'result[{0,2}] = "00";', '--run', '--json').stdout)
        self.assertAlmostEqual(out['outputs']['result'], 1.5707963267948966)
        wrong = partial.replace('-> result[1]', '-> result')
        self.assertIn('bit or a selected bit field', cli(wrong, '--dump', check=False).stderr)

    def test_multidimensional_arrays_keep_copies_and_measurement_paths_independent(self):
        source = HEADER + """array[int[8],2,2] data = {{1,2},{3,4}};
array[int[8],2,2] copied;
qubit[2] q; bit b;
h q[0]; b = measure q[0]; reset q[0];
copied = data;
data[int(b),0] += 5;
data[0,1][0] = true;
if (sizeof(data,1) == 2 && copied[0,0] == 1 && data[-1,0] == 8 && data[0,1][0]) {
    t q[1];
}"""
        report = json.loads(cli(source, '--clifford-t', '--cost', '--run', '--dump', '--json').stdout)
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        self.assertEqual([row['basis'] for row in report['run']['statevector']], ['00'])
        self.assertIn('data[0,1][0] = true;', report['qasm3'])

    def test_constant_array_lookup_specializes_a_measurement_selected_angle(self):
        source = HEADER + """const array[float[64],2] rotations = {0.0, pi/4};
qubit[2] q; bit b;
h q[0]; b = measure q[0];
p(rotations[int(b)]) q[1];
"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertIn('if (b) {', report['qasm3'])
        self.assertIn('t q[1];', report['qasm3'])
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        invalid = cli(HEADER + 'array[int[8],2,2] bad = {{1, 2}, {3}};', check=False)
        self.assertIn('does not match its shape', invalid.stderr)

    def test_counted_loops_keep_feedback_and_specialize_only_quantum_operations(self):
        source = HEADER + """qubit[3] q; bit[3] m;
for int i in [2:-1:0] { p((i+1)*pi/4) q[i]; m[i] = measure q[i]; }
for int j in {0,2,0} { t q[j]; }
"""
        report = json.loads(cli(source, '--clifford-t', '--opt', '0', '--dump', '--cost', '--json').stdout)
        self.assertIn('for int i in [2:-1:0]', report['qasm3'])
        self.assertIn('m[i] = measure q[i];', report['qasm3'])
        self.assertIn('t q[2];', report['qasm3'])
        self.assertEqual(report['measurements'], {'lower': 3, 'upper': 3})
        self.assertEqual(report['t-count'], {'lower': 3, 'upper': 6})
        compact = json.loads(cli(source, '--clifford-t', '--max-loop-variants=2', '--dump', '--cost', '--json').stdout)
        self.assertIn('if (__qasmviz_rotation_', compact['qasm3'])
        self.assertEqual(compact['measurements'], report['measurements'])
        self.assertEqual(compact['t-count'], report['t-count'])

    def test_large_fixed_loops_aggregate_and_while_bounds_remain_unbounded(self):
        source = HEADER + 'qubit q; bit b; for int i in [0:999999999999]{t q;} while(b){x q;}'
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['t-count'], {'lower': 10**12, 'upper': 10**12})
        self.assertEqual(report['gate-count'], {'lower': 10**12, 'upper': None})
        result = cli(source, '--width=0', check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn('--width', result.stderr)

    def test_expected_depth_of_a_long_parallel_feedback_loop_uses_a_work_budget(self):
        source = HEADER + """qubit[129] q; h q[0]; bit m = measure q[0];
for int i in [1:128] { if (m) { t q[i]; } }
"""
        report = json.loads(cli(source, '--clifford-t', '--cost', '--json').stdout)
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 128})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 64, 'denominator': 1})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(report['depth-bounds']['depth'], {'lower': 2, 'upper': 3})

    def test_proven_loop_addresses_do_not_create_portable_dispatch_trees(self):
        source = HEADER + 'qubit[500] q; for int i in [499:-1:0] { h q[i]; }'
        result = json.loads(cli(source, '--clifford-t', '--max-loop-variants=1', '--cost', '--dump', '--json').stdout)
        self.assertNotIn('if (', result['qasm3'])
        self.assertIn('h q[i];', result['qasm3'])
        self.assertEqual(result['gate-count'], {'lower': 500, 'upper': 500})
        self.assertEqual(result['depth'], 1)
        bad = source.replace('[499:-1:0]', '[500:-1:0]')
        failure = cli(bad, '--clifford-t', '--dump', check=False)
        self.assertRegex(failure.stderr, r'index (?:is )?out of range')

    def test_affine_loop_operands_stay_symbolic_when_they_are_in_range_and_distinct(self):
        source = HEADER + """qubit[128] q;
for int i in [0:63] { t q[2*i]; cx q[2*i],q[2*i+1]; }
for int i in [0:63] { x q[-i-1]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--max-loop-variants=1', '--dump', '--cost', '--json').stdout)
        self.assertNotIn('if (', result['qasm3'])
        self.assertEqual(result['t-count'], {'lower': 64, 'upper': 64})
        self.assertEqual(result['cx-count'], {'lower': 64, 'upper': 64})
        overlap = HEADER + 'qubit[16] q; for int i in [0:7] { cx q[i],q[i-16]; }'
        broken = cli(overlap, '--clifford-t', '--dump', check=False)
        self.assertIn('overlapping gate operands', broken.stderr)
        overflow = source.replace('for int i in [0:63]', 'for int[7] i in [0:63]', 1)
        self.assertIn('register index must resolve to an integer', cli(overflow, '--clifford-t', check=False).stderr)

    def test_loop_guards_limit_indices_in_their_respective_arms(self):
        source = HEADER + """qubit[3] q;
for int i in [5:-1:-5] {
    if (i>=2) { if (i==3) { x q[i-3]; } }
    else { if (-2<=i) { x q[i]; } }
}"""
        report = json.loads(cli(source, '--clifford-t', '--max-loop-variants=1',
                                '--dump', '--run', '--json').stdout)
        self.assertIn('h q[i];', report['qasm3'])
        self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['001'])

    def test_loop_guard_limits_the_angle_specialization_budget(self):
        source = HEADER + """qubit q; x q;
for int i in [1:10] { if (i<=2) { p(i*pi/4) q; } }
"""
        result = json.loads(cli(source, '--clifford-t', '--max-loop-variants=2', '--run', '--json').stdout)
        state, = result['statevector']
        self.assertAlmostEqual(state['re'], -2 ** -0.5)
        self.assertAlmostEqual(state['im'], 2 ** -0.5)

    def test_measurement_derived_integer_addresses_use_branch_local_domains(self):
        for prepare, expected in (('', '10'), ('x q[1];', '11')):
            with self.subTest(prepare=prepare):
                source = HEADER + f"""qubit[2] q; {prepare}
bit m = measure q[1]; int n = 2*int(m);
if (n==2) {{ x q[n-4]; }} else {{ x q[n]; }}
"""
                report = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--json').stdout)
                state, = report['run']['statevector']
                self.assertEqual(state['basis'], expected)
                replay = json.loads(cli(report['qasm3'], '--run', '--json').stdout)
                self.assertEqual(replay['statevector'][0]['basis'], expected)

    def test_bit_guard_specializes_only_the_reachable_wire(self):
        source = HEADER + """qubit[1] q; bit m = measure q[0];
if (m) { x q[1-int(m)]; } else { x q[int(m)]; }
"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--json').stdout)
        self.assertEqual(report['qasm3'].count('if ('), 1)
        self.assertEqual(report['run']['statevector'][0]['basis'], '1')

    def test_generated_angles_remain_exact_when_a_block_shadows_pi(self):
        source = HEADER + """qubit[3] q; h q[0];
{ const int pi = 1;
  negctrl @ ecr q[0],q[1],q[2];
  inv @ u2(0,0) q[2];
  rz(π/2) q[0]; }
"""
        reference = source.replace('const int pi = 1;', '')
        for flags in ([], ['--clifford-t']):
            with self.subTest(flags=flags):
                expected = json.loads(cli(reference, *flags, '--run', '--json').stdout)['statevector']
                report = json.loads(cli(source, *flags, '--dump', '--run', '--json').stdout)
                replay = json.loads(cli(report['qasm3'], '--run', '--json').stdout)['statevector']
                for actual in (report['run']['statevector'], replay):
                    self.assertEqual([entry['basis'] for entry in actual], [entry['basis'] for entry in expected])
                    for row, target in zip(actual, expected):
                        self.assertAlmostEqual(row['re'], target['re'])
                        self.assertAlmostEqual(row['im'], target['im'])

    def test_optimizer_matches_reversed_operands_of_symmetric_gates(self):
        source = HEADER + """qubit[2] q;
h q[0];
cp(pi/2) q[0],q[1]; cp(-pi/2) q[1],q[0];
cz q[0],q[1]; cz q[1],q[0];
ryy(pi/2) q[0],q[1]; ryy(-pi/2) q[1],q[0];
"""
        result = json.loads(cli(source, '--clifford-t', '--opt=3', '--cost', '--dump', '--json').stdout)
        self.assertEqual(result['gate-count'], {'lower': 1, 'upper': 1})
        self.assertIn('h q[0]', result['qasm3'])

    def test_optimizer_keeps_the_phase_of_fused_rotations_in_a_shadowing_scope(self):
        source = HEADER + """qubit q; x q;
{ const int pi = 1; p(π/4) q; p(π/4) q; }
"""
        result = json.loads(cli(source, '--clifford-t', '--opt=3', '--cost', '--run', '--json').stdout)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 0})
        state, = result['run']['statevector']
        self.assertAlmostEqual(state['re'], 0)
        self.assertAlmostEqual(state['im'], 1)

    def test_while_and_break_execute_their_guards_on_each_iteration(self):
        source = HEADER + """qubit q; bit m;
x q; m = measure q;
while (m) { reset q; m = measure q; }
for int k in [1:3] { if (k == 2) continue; t q; if (k == 3) break; s q; }"""
        report = json.loads(cli(source, '--json').stdout)
        for name, expected in [('t-count', 2), ('measurements', 2), ('resets', 1)]:
            self.assertEqual(report['expected-counts'][name], {'numerator': expected, 'denominator': 1})

    def test_counted_while_specializes_addresses_and_proves_trip_count(self):
        source = HEADER + """qubit[3] q; int[8] index = 2;
while (index >= 0) { x q[index]; index -= 1; }"""
        out = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--cost', '--json').stdout)
        self.assertIn('while (index >= 0)', out['qasm3'])
        self.assertNotIn('x q[index]', out['qasm3'])
        self.assertEqual([entry['basis'] for entry in out['run']['statevector']], ['111'])
        self.assertEqual(out['gate-count'], {'lower': 12, 'upper': 12})
        self.assertEqual(out['depth'], 4)

    def test_induction_proof_rejects_wraparound_and_shadowed_updates(self):
        for code in (
            'uint[2] i = 3; while (i <= 3) { t q; i += 1; }',
            'int i = 0; while (i < 2) { int i = 7; t q; i += 1; }',
            'int i = 1; while (i != 0) { t q; i -= 2; }',
        ):
            with self.subTest(code=code):
                out = json.loads(cli(HEADER + 'qubit q; ' + code, '--json').stdout)
                self.assertIsNone(out['t-count']['upper'])

    def test_switch_costs_and_qasm2_preserve_measurement_cases(self):
        code = """OPENQASM 3.1; include "stdgates.inc";
qubit[2] q; bit b; const int one = 1;
h q[0]; b = measure q[0]; reset q[0];
switch (int(b)) {
    case one, 2 { t q[1]; t q[1]; x q[1]; }
    case 3 { h q[1]; }
    default { x q[1]; }
}"""
        result = json.loads(cli(code, '--clifford-t', '--opt', '0', '--dump', '--dump2', '--cost', '--run', '--json').stdout)
        self.assertIn('OPENQASM 3.1', result['qasm3'])
        self.assertIn('switch (int(b))', result['qasm3'])
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertIn('if (c == 1) t q[1];', result['qasm2'])
        self.assertIn('if (c == 0) h q[1];', result['qasm2'])
        self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['01'])

    def test_switch_feedback_uses_exclusive_cases_and_default(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[3] m = measure q[0:2];
switch (int(m)) {
    case 0, 2, 4 { t q[10]; }
    case 1 { t q[11]; t q[11]; }
    case 7 { t q[10]; t q[11]; }
    default { h q[11]; }
}
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 7, 'denominator': 8})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 25, 'denominator': 8})
        self.assertEqual(report['depth-bounds']['t-depth'], {'lower': 0, 'upper': 2})

    def test_switch_subroutine_returns_and_label_validation(self):
        source = HEADER + """def select(int i) -> int {
switch(i) { case 1 { return 7; } default { return 0; } } }
qubit q; int v = select(1); if (v == 7) { x q; }"""
        shot = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in shot['statevector']], ['1'])
        for selector, labels, diagnostic in (
            ('true', 'case 1 { }', 'selector must be an integer'),
            ('n', 'case n { }', 'case label must be a constant'),
            ('n', 'case 1, 2-1 { }', 'duplicate switch'),
        ):
            with self.subTest(selector=selector, labels=labels):
                error = cli(HEADER + f'int n = 1; switch({selector}){{{labels}}}', check=False)
                self.assertIn(diagnostic, error.stderr)

    def test_epsilon_requires_a_clifford_target_and_finite_budget(self):
        source = HEADER + 'qubit q; h q;'
        for args in (['--eps', '0.1'], ['--clifford-t', '--eps=nan'], ['--clifford-t', '--eps=1.1']):
            reply = cli(source, *args, check=False)
            self.assertEqual(reply.returncode, 2)
            self.assertIn('--eps', reply.stderr)

    def test_cyclosynth_flag_requires_a_supported_target_and_build(self):
        help_text = cli('', '--help').stdout
        self.assertIn('--use-cyclosynth', help_text)
        for args in ([], ['--cx-u']):
            error = cli('', *args, '--use-cyclosynth', check=False)
            self.assertEqual(error.returncode, 2)
            self.assertIn('--use-cyclosynth requires --clifford-t', error.stderr)
        error = cli('', '--clifford-t', '--use-cyclosynth=false', check=False)
        self.assertIn('takes no value', error.stderr)
        if 'Cyclosynth: available' not in help_text:
            source = HEADER + 'qubit q; rz(pi/7) q;'
            for flags in (['--use-cyclosynth', '--clifford-t'], ['--clifford-st']):
                error = cli(source, *flags, '--dump', check=False)
                self.assertEqual(error.returncode, 2)
                self.assertIn('CYCLOSYNTH=1', error.stderr)

    def test_gridsynth_default_and_joint_cyclosynth_in_one_executable(self):
        help_text = cli('', '--help').stdout
        if 'Cyclosynth: available' not in help_text:
            self.skipTest('cyclosynth is disabled')
        source = HEADER + 'qubit q; U(0.82,-0.4,0.315) q;'
        opts = ('--eps=1e-4', '--opt=0', '--json')
        joint = json.loads(cli(source, '--use-cyclosynth', '--clifford-t', *opts).stdout)
        if 'Approximate synthesis: available' not in help_text:
            error = cli(source, '--clifford-t', *opts, check=False)
            self.assertEqual(error.returncode, 2)
            self.assertIn('--use-cyclosynth', error.stderr)
            return
        # Default lowering still decomposes U into three axial rotations.
        axial = HEADER + 'qubit q; p(0.315) q; ry(0.82) q; p(-0.4) q; gphase(0.41);'
        default = json.loads(cli(source, '--clifford-t', *opts).stdout)
        self.assertEqual(default, json.loads(cli(axial, '--clifford-t', *opts).stdout))
        self.assertLess(joint['t-count']['upper'], default['t-count']['lower'])

    def test_cyclosynth_selection_survives_runtime_angle_budget_split(self):
        if 'Cyclosynth: available' not in cli('', '--help').stdout:
            self.skipTest('cyclosynth is disabled')
        args = ('--clifford-t-ext', '--use-cyclosynth', '--opt=0', '--dump')
        source = HEADER + 'input angle[4] a; qubit q; h q; p(a) q;'
        dynamic = cli(source, *args, '--eps=1e-3', '--max-loop-variants=1').stdout
        # The least significant bit contributes pi/8. Four bits and four
        # shares per bit give it 1/16 of the original precision budget.
        static = cli(HEADER + 'qubit q; h q; p(pi/8) q;', *args, '--eps=6.25e-5').stdout
        block = dynamic.split('if (a[0]) {', 1)[1].split('}', 1)[0]
        self.assertEqual(block.split(), static.split('h q;', 1)[1].split())

    def test_cyclosynth_phase_sensitive_unitaries(self):
        if 'Cyclosynth: available' not in cli('', '--help').stdout:
            self.skipTest('cyclosynth is disabled')
        for flag in ('--clifford-t', '--clifford-st'):
            for op in ('rz(-pi/7)', 'U(0.39,-0.75,1.12)'):
                with self.subTest(flag=flag, op=op):
                    source = HEADER + f'qubit q; h q; {op} q;'
                    raw = json.loads(cli(source, '--run', '--json').stdout)['statevector']
                    backend = ['--use-cyclosynth'] if flag == '--clifford-t' else []
                    result = json.loads(cli(source, flag, *backend, '--eps=1e-4', '--dump', '--run', '--json').stdout)
                    replay = json.loads(cli(result['qasm3'], '--run', '--json').stdout)
                    for state in (result['run']['statevector'], replay['statevector']):
                        error = sum(abs(complex(a['re'], a['im']) - complex(b['re'], b['im']))**2
                                    for a, b in zip(raw, state, strict=True))
                        self.assertLessEqual(error, 1e-8)
                    self.assertNotIn('U(', result['qasm3'])
                    self.assertNotIn('rz(', result['qasm3'])

    def test_exact_sqrt_t_targets_and_exports(self):
        for flag in ('--clifford-st', '--clifford-st-ext', '--clifford-st-ext=[s,sx,ecr]'):
            for k in (1, -1, 3, 7, 9, -11):
                with self.subTest(flag=flag, k=k):
                    source = HEADER + f'qubit q; ry({k}*pi/8) q;'
                    raw = json.loads(cli(source, '--run', '--json').stdout)['statevector']
                    result = json.loads(cli(source, flag, '--cost', '--dump', '--dump2', '--run', '--json').stdout)
                    counts = result['gates']['gates']
                    self.assertEqual(counts.get('st', 0) + counts.get('stdg', 0), 1)
                    self.assertEqual(result['t-count']['upper'], 0)
                    states = [result['run']['statevector']]
                    for fmt in ('qasm3', 'qasm2'):
                        states.append(json.loads(cli(result[fmt], '--run', '--json').stdout)['statevector'])
                    for state in states:
                        for a, b in zip(raw, state, strict=True):
                            self.assertEqual(a['basis'], b['basis'])
                            self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_sqrt_t_scheduling_tracks_parallel_critical_paths(self):
        source = HEADER + 'qubit[2] q; t q[0]; p(-pi/8) q[1]; cx q[1],q[0]; t q[0];'
        report = json.loads(cli(source, '--clifford-st', '--json').stdout)
        for name, total, depth in [('t', 2, 2), ('st', 1, 1), ('weighted-t', 5, 4)]:
            self.assertEqual(report[name + '-count'], {'lower': total, 'upper': total})
            self.assertEqual(report[name + '-depth'], depth)
        raw = json.loads(cli(HEADER + 'qubit q; t q;', '--clifford-t', '--json').stdout)
        self.assertNotIn('st-count', raw)
        self.assertNotIn('weighted-t-depth', raw)

    def test_sqrt_t_feedback_combines_weights_before_joining_branches(self):
        source = HEADER + """qubit[3] q; h q[0]; bit c = measure q[0];
if (c) { p(pi/8) q[1]; } else { t q[2]; }
"""
        report = json.loads(cli(source, '--clifford-st-ext', '--json').stdout)
        self.assertEqual(report['weighted-t-count'], {'lower': 1, 'upper': 3})
        for name, denominator in [('st', 2), ('t', 2), ('weighted-t', 1)]:
            value = {'numerator': 2 if name == 'weighted-t' else 1, 'denominator': denominator}
            self.assertEqual(report['expected-counts'][name + '-count'], value)
            self.assertEqual(report['expected-depths'][name + '-depth'], value)

    def test_sqrt_t_decimal_and_controlled_phases(self):
        source = HEADER + """qubit[2] q; h q; ctrl @ t q[0],q[1]; p(0.39269908169872414) q[0];"""
        report = json.loads(cli(source, '--clifford-st', '--opt=0', '--cost', '--run', '--json').stdout)
        self.assertEqual(report['st-count'], {'lower': 4, 'upper': 4})
        expected = json.loads(cli(source, '--run', '--json').stdout)['statevector']
        for a, b in zip(expected, report['run']['statevector'], strict=True):
            self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_sqrt_t_target_validation(self):
        for other in ('--clifford-t', '--cx-u', '--clifford-st-ext'):
            self.assertIn('at most one target', cli('', '--clifford-st', other, check=False).stderr)
        self.assertIn('bracketed', cli('', '--clifford-st-ext=bad', check=False).stderr)

    def test_approximation_is_never_assumed_in_unsynthesized_costs(self):
        source = HEADER + 'qubit q; rz(0.7853981633974484) q;'
        out = json.loads(cli(source, '--json').stdout)
        self.assertEqual(out['t-count'], {'lower': 0, 'upper': None})
        compiled = cli(source, '--clifford-t', '--dump', check=False)
        help_text = cli('', '--help').stdout
        if 'Approximate synthesis: available' in help_text:
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
        else:
            self.assertEqual(compiled.returncode, 2)
            self.assertIn('approximate synthesis', compiled.stderr)

    def test_nested_subroutines_expand_on_all_paths_and_respect_the_budget(self):
        source = (ROOT / 'tests/circuits/mbu-subroutines.qasm').read_text()
        for target in ([], ['--clifford-t']):
            out = json.loads(cli(source, *target, '--dump', '--cost', '--json').stdout)
            self.assertNotIn('def ', out['qasm3'])
            self.assertEqual(out['width'], 11)
            self.assertEqual(out['measurements'], {'lower': 12, 'upper': 12})
        result = cli(source, '--max-inline-statements=3', check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn('--max-inline-statements', result.stderr)

    def test_nested_value_calls_run_in_order_and_short_circuit(self):
        source = HEADER + """def advance(qubit p) -> bit { x p; return measure p; }
def equal(int a, int b) -> bool { return a == b; }
qubit[4] q; output int n;
if (false && advance(q[1])) { x q[2]; }
if (true || advance(q[1])) { n = 1; }
if (equal(2*int(advance(q[0])), 2*int(!advance(q[0])))) { n += 3; t q[3]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['outputs']['n'], 4)
        self.assertEqual(result['run']['statevector'][0]['basis'], '0000')
        self.assertEqual(result['expected-counts']['measurements'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])

    def test_short_circuit_preserves_conditional_measurement_cost(self):
        source = HEADER + """def read(qubit p) -> bit { return measure p; }
qubit[2] q; h q[0]; x q[1];
if (read(q[0]) == true && read(q[1]) == true) { t q[0]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(result['measurements'], {'lower': 1, 'upper': 2})
        self.assertEqual(result['expected-counts']['measurements'], {'numerator': 3, 'denominator': 2})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})

    def test_end_exits_nested_loops_and_preserves_the_final_wire_order(self):
        source = HEADER + """qubit[2] q;
for int i in [0:4] {
  for int j in [0:3] { x q[0]; end; }
  t q[0];
}
swap q[0],q[1];
"""
        result = json.loads(cli(source, '--dump2', '--dump', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['statevector'][0]['basis'], '10')
        self.assertEqual(result['gate-count'], {'lower': 1, 'upper': 1})
        self.assertEqual(result['depth'], 1)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 0})
        self.assertIn('end;', result['qasm3'])
        self.assertIn('x q[0];', result['qasm2'])
        self.assertNotIn('swap', result['qasm2'])
        declaration = json.loads(cli(HEADER + 'end; qubit[2] q; t q[0];', '--json').stdout)
        self.assertEqual(declaration['width'], 2)
        self.assertEqual(declaration['t-count'], {'lower': 0, 'upper': 0})

    def test_end_inside_a_function_terminates_only_the_selected_path(self):
        source = HEADER + """def stop(qubit p) -> bool { x p; end; }
qubit[2] q; output bit readout;
h q[0]; readout = measure q[0];
if (readout) { if (stop(q[1])) { h q[1]; } }
t q[1];
"""
        result = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 1})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        shot = json.loads(cli(source, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual(shot['statevector'][0]['basis'], '11' if shot['outputs']['readout'] else '00')

        guard_only = HEADER + 'qubit[2] q; h q[0]; bit b=measure q[0]; if(b) end; t q[1];'
        report = json.loads(cli(guard_only, '--json').stdout)
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 5, 'denominator': 2})
        self.assertIn('conditional program termination', cli(guard_only, '--dump2', check=False).stderr)

    def test_an_early_return_exits_nested_loops_and_keeps_lexical_bindings(self):
        source = HEADER + """qubit q; const int initial = 1;
def f(qubit p, int n) -> bit {
  for int i in [0:2] {
    if (n == initial) { x p; return measure p; }
    t p;
  }
  return false;
}
bit r;
{ int initial = 7; r = f(q, 1); }
if (r) { s q; }"""
        out = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertIn('break;', out['qasm3'])
        self.assertEqual(out['expected-counts']['t-count'], {'numerator': 0, 'denominator': 1})
        self.assertEqual(out['expected-counts']['measurements'], {'numerator': 1, 'denominator': 1})

    def test_recursive_quantum_subroutines_get_a_diagnostic(self):
        source = HEADER + 'def f(qubit p) { f(p); } qubit q; f(q);'
        reply = cli(source, '--clifford-t', '--dump', check=False)
        self.assertEqual(reply.returncode, 2)
        self.assertIn('recursive', reply.stderr)

    def test_subroutines_resolve_only_names_visible_at_the_definition(self):
        positive = HEADER + """const int n=3;
def helper() -> int { return n; }
def f() -> int { return helper(); }
output int value;
{ const int n=8; value = f(); }
"""
        self.assertEqual(json.loads(cli(positive, '--run', '--json').stdout)['outputs']['value'], 3)
        cases = (
            ('int n=2; def f() -> int { return n; } int x=f();', 'n is not in scope'),
            ('qubit q; def f() { h q; } f();', 'q is not in scope'),
            ('def f() -> int { return n; } const int n=2; int x=f();', 'n is not in scope'),
            ('def f() -> int { return g(); } def g() -> int { return 2; } int x=f();', 'g was declared after f'),
        )
        for body, reason in cases:
            with self.subTest(body=body):
                self.assertIn(reason, cli(HEADER + body, '--dump', check=False).stderr)

    def test_array_subroutine_arguments_are_borrowed_with_their_shape(self):
        source = HEADER + """def bump(mutable array[int[16], #dim=1] a, int step) -> int {
  a[0] += step;
  return a[0];
}
def size(readonly array[int[16], 3] a) -> int { return sizeof(a); }
def sum(int a, int b) -> int { return a + b; }
array[int[16], 3] data = {1, 2, 3};
output int value;
output int stored;
qubit q;
value = 10*data[0] + bump(data, size(data));
stored = sum(data[0], bump(data, 2));
if (stored==10 && data[0]==6) { x q; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs'], {'value': 14, 'stored': 10})
        self.assertEqual(result['run']['statevector'][0]['basis'], '1')
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])

    def test_array_parameter_shape_and_mutability_are_checked(self):
        cases = (
            ('def f(readonly array[int, 2] a) { a[0]=1; } array[int, 2] a; f(a);', 'cannot write a readonly array'),
            ('def f(mutable array[int, 2] a) {} const array[int, 2] a={0,1}; f(a);', 'requires a writable array'),
            ('def f(readonly array[int, 2] a) {} array[float, 2] a; f(a);', 'element type'),
            ('def f(readonly array[int, 2] a) {} array[int, 3] a; f(a);', 'shape does not match'),
            ('def f(readonly array[int, #dim=2] a) {} array[int, 3] a; f(a);', 'rank does not match'),
            ('def f(mutable array[int, 2] a, mutable array[int, 2] b) {} array[int, 2] a; f(a,a);', 'overlapping mutable'),
        )
        for body, error in cases:
            with self.subTest(body=body):
                self.assertIn(error, cli(HEADER + body, '--dump', check=False).stderr)

    def test_multidimensional_array_slices_copy_before_an_overlapping_write(self):
        source = HEADER + """array[int, 2, 4] matrix = {{1,2,3,4},{5,6,7,8}};
array[int, 2] column = matrix[:,1];
matrix[0,1:3] = matrix[0,0:2];
matrix[1,3:-1:2] = column;
const int width = sizeof(matrix[:,1:2], 1);
output int result;
result = 1000*matrix[0,3] + 100*matrix[1,2] + 10*matrix[1,3] + width;
"""
        result = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs']['result'], 3622)
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = source.replace('matrix[1,3:-1:2] = column', 'matrix[1,3:-1:1] = column')
        self.assertIn('same shape and element type', cli(invalid, '--dump', check=False).stderr)

    def test_slice_copy_preserves_measurement_dependencies(self):
        source = HEADER + """qubit[2] q; array[int, 3] buf = {0,0,0};
h q[0]; bit b = measure q[0]; buf[0] = int(b);
buf[1:2] = buf[0:1];
if (buf[1]) { t q[1]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 5, 'denominator': 2})

    def test_concatenation_copies_array_sections_and_orders_register_bits(self):
        source = HEADER + """array[int, 3] a = {1,2,3};
array[int, 4] b = a[0:1] ++ a[2:-1:1];
b[0:3] = b[2:3] ++ a[0:1];
a[0] = 9;
qubit q; x q;
bit m = measure q;
output bit[3] flags;
output int result;
flags = m ++ bit(true) ++ bit(false);
result = 1000*b[0] + 100*b[1] + 10*b[2] + b[3];
"""
        result = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs'], {'flags': '011', 'result': 3212})
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = source.replace('array[int, 4] b', 'array[int, 3] b')
        self.assertIn('same shape and element type', cli(invalid, '--dump', check=False).stderr)

    def test_array_subroutines_borrow_strided_sections_without_copying(self):
        source = HEADER + """def add(mutable array[int, #dim=1] data) {
  for int i in [0:sizeof(data)-1] { data[i] += 10; }
}
def forward(mutable array[int, 3] data) { add(data[2:-1:1]); }
def separate(mutable array[int, 3] even, mutable array[int, 3] odd) {
  even[-1] += 100;
  odd[1] += 1000;
}
array[int, 2, 6] buf = {{0,0,0,0,0,0},{1,2,3,4,5,6}};
forward(buf[1,5:-2:1]);
separate(buf[1,0:2:4], buf[1,1:2:5]);
output int a; output int b; output int c; output int d;
a = buf[1,1]; b = buf[1,3]; c = buf[1,4]; d = buf[1,5];
"""
        result = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs'], {'a': 12, 'b': 1014, 'c': 105, 'd': 6})
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = source.replace('buf[1,1:2:5]', 'buf[1,2:4]')
        self.assertIn('overlapping mutable', cli(invalid, '--dump', check=False).stderr)

    def test_array_casts_preserve_shape_truncate_elements_and_keep_copies(self):
        source = HEADER + """def lower(int value) -> int { return value + 1; }
array[float[64], 2, 2] input_data = {{1.75, -2.25}, {3.5, 4.5}};
output array[int[8], 2, 2] converted;
converted = array[int[8], 2, 2](input_data);
input_data[0,0] = 99.0;
output float selected;
selected = array[float[32], 2](converted[0,:])[1];
output int sum;
sum = lower(0);
for int i in array[int,2](input_data[1,:]) { sum += i; }
array[int[8], 2, 2](input_data);
"""
        result = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs'], {'converted': [[1, -2], [3, 4]], 'selected': -2, 'sum': 8})
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = HEADER + 'array[int, 3] a={1,2,3}; array[float,2](a);'
        self.assertIn('same shape and element type', cli(invalid, check=False).stderr)

    def test_subroutines_borrow_runtime_strided_ranges_and_nested_slices(self):
        source = HEADER + """def change(mutable array[int[8], #dim=1] row) {
    for int i in [0:sizeof(row)-1] { row[i] += 10; }
    row[-1] += 1;
}
def select(mutable array[int[8], #dim=1] row, int last) { change(row[1:last]); }
qubit q; x q; bit measured = measure q; reset q;
output array[int[8],2,5] table;
table = {{0,1,2,3,4},{5,6,7,8,9}};
int stride = -2; int stop = -5;
select(table[0,-int(measured):stride:stop],2);
if (table[0,0] == 11) { x q; t q; }
"""
        report = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual(report['run']['outputs']['table'], [[11, 1, 12, 3, 4], [5, 6, 7, 8, 9]])
        self.assertEqual(report['run']['statevector'][0]['basis'], '1')
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])
        invalid = source.replace('stop = -5', 'stop = -6')
        self.assertIn('array index out of range', cli(invalid, '--run', check=False).stderr)

    def test_borrowed_array_rows_capture_runtime_indices_before_other_arguments(self):
        source = HEADER + """def update(mutable array[int, 3] row, int by) { row[0] += by; }
def change(mutable array[int, 1] index) -> int { index[0] = 0; return 10; }
def nested(mutable array[int, 2, 3] rows, int number) { update(rows[number,:], 20); }
output array[int, 2, 3] data;
data = {{1,2,3},{4,5,6}};
array[int, 1] selector = {1};
update(data[selector[0],2:-1:0], change(selector));
nested(data[1:-1:0,:], 1);
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs']['data'], [[21, 2, 3], [4, 5, 16]])
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = source.replace('data[1:-1:0,:], 1', 'data[1:-1:0,:], 2')
        self.assertIn('array index out of range', cli(invalid, '--run', check=False).stderr)

    def test_bit_slices_of_array_elements_preserve_sign_order_and_angle_bits(self):
        source = HEADER + """def write_bits(mutable array[int[8], 2] data) {
  data[0][0:4] = "10101";
  data[0][1:2:5] ^= "011";
  data[1][{1,7}] = "11";
}
array[int[8], 2] values = {0, 0};
array[angle[4], 1] angles = {pi};
write_bits(values[0:1]);
angles[0][0:1] = "01";
output int packed; output int signed_value; output bit[3] ordered; output bit[4] phase_bits;
packed = values[0]; signed_value = values[1];
ordered = values[0][4:-2:0]; phase_bits = bit[4](angles[0]);
"""
        report = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertEqual(report['run']['outputs'], {'packed': 31, 'signed_value': -126,
                                                    'ordered': '111', 'phase_bits': '1001'})
        self.assertIn('][{1, 7}]', report['qasm3'])
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])

    def test_indexing_casts_concatenations_and_returned_readouts(self):
        source = HEADER + """def acquire(qubit[2] wires) -> bit[2] { return measure wires; }
qubit[3] q; x q[0];
output bit measured; output bit[2] low; output bit[2] joined; output bit nested;
measured = acquire(q[0:1])[0];
low = bit[4](uint[4](13))[2:-1:1];
joined = ("10" ++ "01")[2:-1:1];
nested = uint[8](210)[3:4][1];
if (measured && nested) { x q[2]; }
"""
        report = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual(report['run']['outputs'], {'measured': 1, 'low': '01', 'joined': '11', 'nested': 1})
        self.assertEqual(report['run']['statevector'][0]['basis'], '101')
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])

    def test_array_view_cannot_index_other_elements_of_the_root_array(self):
        source = HEADER + """def update(mutable array[int, 2] data, int at) { data[at] = 10; }
array[int, 5] a = {0,0,0,0,0}; update(a[1:2], 2);"""
        reply = cli(source, '--run', check=False)
        self.assertEqual(reply.returncode, 2)
        self.assertIn('array index out of range', reply.stderr)

    def test_writing_a_for_iterator_does_not_change_its_next_value(self):
        source = HEADER + """qubit q; output int total; total = 0;
for int i in [0:2] {
  total += i;
  i += 2;
  if (i > 2) { t q; }
}
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['outputs']['total'], 3)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 2, 'denominator': 1})

    def test_for_over_array_sections_and_discrete_scalar_values(self):
        source = HEADER + """const array[int, 4] turns = {1,0,1,2};
array[float[32], 3] samples = {0.5, 1.5, 2.0};
qubit q; x q;
for int k in turns[2:-1:0] { p(k*pi/4) q; }
output float[32] total; total = 0.0;
for float[32] n in samples[0:1] { total += n; }
for float[32] n in {0.5, -0.25} { total += n; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--dump', '--json').stdout)
        self.assertEqual(result['run']['outputs']['total'], 2.25)
        self.assertAlmostEqual(result['run']['statevector'][0]['im'], 1)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout)['outputs']['total'], 2.25)

    def test_for_over_a_bit_alias_preserves_order_and_readout_dependencies(self):
        source = HEADER + """qubit[3] q; output int total; total=0;
h q[0]; x q[1]; bit[2] readout = measure q[0:1];
let reversed = readout[1:-1:0];
for bit b in reversed { total = total*2 + int(b); if (b) { t q[2]; } b=false; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertIn(result['run']['outputs']['total'], (2, 3))
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 3, 'denominator': 2})

    def test_transpilation_specializes_register_and_angle_feedback(self):
        source = HEADER + """qubit[4] q;
x q[1]; bit[2] observed = measure q[0:1];
let reversed = observed[1:-1:0];
angle[3] theta = angle[3](uint[3](uint(reversed)));
x q[2 + int(reversed[0])];
p(theta) q[3];
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        state = result['run']['statevector'][0]
        self.assertEqual(state['basis'], '0101')
        self.assertAlmostEqual(state['re'], 2 ** -0.5)
        self.assertAlmostEqual(state['im'], 2 ** -0.5)
        self.assertIn('uint(bit[3](theta))', result['qasm3'])
        replay = json.loads(cli(result['qasm3'], '--run', '--json').stdout)['statevector'][0]
        self.assertEqual(replay['basis'], state['basis'])
        self.assertAlmostEqual(replay['re'], state['re'])

    def test_multiple_feedback_values_share_the_variant_budget(self):
        source = HEADER + """qubit[4] q; bit a; bit b;
x q[0]; a = measure q[0]; b = measure q[1];
t q[2*int(a) + int(b)];
"""
        self.assertEqual(cli(source, '--clifford-t', '--max-loop-variants=4', '--dump').returncode, 0)
        symbolic = cli(source, '--clifford-t', '--max-loop-variants=3', '--dump').stdout
        self.assertIn('t q[2*int(a) + int(b)];', symbolic)
        varying_angle = source.replace('t q[2*int(a) + int(b)]', 'p((2*int(a)+int(b))*pi/4) q[2]')
        self.assertEqual(cli(varying_angle, '--clifford-t', '--max-loop-variants=4', '--dump').returncode, 0)
        compact = cli(varying_angle, '--clifford-t', '--max-loop-variants=3', '--dump').stdout
        self.assertIn('if (__qasmviz_rotation_', compact)
        power = source.replace('t q[2*int(a) + int(b)]',
                               'pow(float[64](1+2*int(a)+int(b))/3) @ U((1+int(a))*pi/3,0,0) q[2]')
        failed = cli(power, '--clifford-t', '--max-loop-variants=3', '--dump', check=False)
        self.assertIn('--max-loop-variants', failed.stderr)

    def test_portable_gate_broadcasts_keep_symbolic_index_set_order(self):
        source = HEADER + """input int a; input int b; qubit[5] q;
x q[a]; cx q[{a,b}], q[{4,3}];
"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertEqual(report['cx-count'], {'lower': 2, 'upper': 2})
        for a, b, expected in ((1, 2, '01001'), (2, 1, '00101')):
            compiled = json.loads(cli(report['qasm3'], '--run', '--input', f'a={a}', '--input', f'b={b}',
                                      '--json').stdout)
            self.assertEqual([entry['basis'] for entry in compiled['statevector']], [expected])
        overlapping = HEADER + 'input int i; qubit[4] q; cx q[{0,i}], q[0];'
        self.assertIn('overlapping gate operands', cli(overlapping, '--clifford-t', check=False).stderr)

    def test_correlated_range_bounds_do_not_require_invalid_cartesian_variants(self):
        source = HEADER + """qubit[5] q; x q[4]; bit m = measure q[4];
int lo=1; int hi=1;
if (m) { lo=3; hi=3; }
x q[lo:hi];
"""
        raw = json.loads(cli(source, '--run', '--json').stdout)
        compiled = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in raw['statevector']], ['00011'])
        self.assertIn('for int', compiled['qasm3'])
        self.assertEqual([entry['basis'] for entry in compiled['run']['statevector']], ['00011'])

    def test_portable_targets_lower_one_symbolic_broadcast_range_to_a_loop(self):
        source = HEADER + """input int first; input int last; input int stride;
qubit[7] q; x q[0];
x q[first:stride:last];
ctrl @ s q[0], q[first:stride:last];
"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertIn('for int ', report['qasm3'])
        self.assertEqual(report['t-count'], {'lower': 3, 'upper': 21})
        for first, last, stride in ((1, 6, 2), (-2, 1, -2)):
            with self.subTest(stride=stride):
                inputs = ('--input', f'first={first}', '--input', f'last={last}', '--input', f'stride={stride}')
                raw = json.loads(cli(source, *inputs, '--run', '--json').stdout)
                compiled = json.loads(cli(report['qasm3'], *inputs, '--run', '--json').stdout)
                [expected] = raw['statevector']
                [actual] = compiled['statevector']
                self.assertEqual(actual['basis'], expected['basis'])
                self.assertAlmostEqual(complex(actual['re'], actual['im']), complex(expected['re'], expected['im']))

    def test_two_registers_with_the_same_runtime_range_share_a_broadcast_loop(self):
        source = HEADER + """input int last; qubit[5] a; qubit[5] b;
x a[0:last]; cx a[0:last], b[0:last];
"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertEqual(report['cx-count'], {'lower': 1, 'upper': 5})
        compiled = json.loads(cli(report['qasm3'], '--input', 'last=2', '--run', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in compiled['statevector']], ['1110011100'])

    def test_transpilation_tracks_small_result_sets_in_wide_classical_variables(self):
        source = HEADER + """qubit[4] q; h q[0]; bit m = measure q[0];
int[64] address = 1;
if (m) { address = 2; }
address += 1;
int[64] turns = 3 - int(m);
x q[address];
p(turns*pi/4) q[address];
"""
        reply = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--cost', '--json').stdout)
        self.assertIn('address <= 2', reply['qasm3'])
        self.assertIn('turns <= 2', reply['qasm3'])
        self.assertEqual(reply['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        state = reply['run']['statevector'][0]
        if reply['run']['clbits'] == '1':
            self.assertEqual(state['basis'], '1001')
            self.assertAlmostEqual(state['im'], 1)
        else:
            self.assertEqual(state['basis'], '0010')
            self.assertAlmostEqual(state['im'], 2 ** -0.5)

    def test_runtime_domain_proof_discards_stale_values_and_unknown_paths(self):
        input_path = HEADER + """input int[64] unknown;
qubit[4] q; bit m; x q[0]; m = measure q[0]; int n = 1;
if (m) { n = unknown; }
h q[0]; p(n*n*pi/4) q[0];
"""
        loop_path = HEADER + """qubit[4] q; int n = 1; h q[0];
for int k in [0:1] { p(n*n*pi/4) q[0]; n += 1; }
"""
        for source, inputs in ((input_path, ('--input=unknown=7',)), (loop_path, ())):
            with self.subTest(source=source):
                lowered = cli(source, '--clifford-t', '--dump').stdout
                self.assertIn('uint[3](int(n*n))', lowered)
                raw = json.loads(cli(source, *inputs, '--run', '--json').stdout)['statevector']
                actual = json.loads(cli(lowered, *inputs, '--run', '--json').stdout)['statevector']
                for a, b in zip(raw, actual, strict=True):
                    self.assertEqual(a['basis'], b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))
        alias = HEADER + """qubit[2] q; bit m = false; let view=m;
view = true; x q[int(m)];
"""
        report = json.loads(cli(alias, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertIn('if (m)', report['qasm3'])
        self.assertEqual(report['run']['statevector'][0]['basis'], '01')

    def test_portable_targets_keep_unbounded_runtime_wire_addresses(self):
        source = HEADER + """input int[64] address; qubit[4] q;
x q[0]; bit selected = measure q[0];
x q[address];
p((1+int(selected))*pi/4) q[address];
cx q[address], q[3];
"""
        for flags in (['--clifford-t'], ['--cz-rx']):
            report = json.loads(cli(source, *flags, '--dump', '--cost', '--json').stdout)
            self.assertIn('q[address]', report['qasm3'])
            self.assertIn('if (selected)', report['qasm3'])
            compiled = json.loads(cli(report['qasm3'], '--run', '--input', 'address=1', '--json').stdout)
            [state] = compiled['statevector']
            self.assertEqual(state['basis'], '1101')
            self.assertAlmostEqual(complex(state['re'], state['im']), 1j)
        overlapping = HEADER + 'input int i; qubit[3] q; cx q[i], q[i];'
        self.assertIn('overlapping gate operands', cli(overlapping, '--clifford-t', check=False).stderr)

    def test_real_power_can_use_a_measurement_derived_exponent(self):
        source = HEADER + """qubit[2] q; x q[0]; bit m = measure q[0];
pow(int(m)/2.0) @ x q[1];"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        state = {v['basis']: complex(v['re'], v['im']) for v in result['run']['statevector']}
        self.assertEqual(set(state), {'10', '11'})
        self.assertAlmostEqual(state['10'], (1+1j)/2)
        self.assertAlmostEqual(state['11'], (1-1j)/2)

    def test_continuous_powers_of_fixed_one_qubit_gates_lower_with_their_phases(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input float[64] exponent; qubit[2] q; h q;
pow(exponent) @ U(0.71,-0.23,0.4) q[1];
negctrl @ pow(exponent) @ U(0.93,0.4,-0.7) q[0],q[1];
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertNotIn('pow(', lowered)
        self.assertIn('if (__qasmviz_rotation_', lowered)
        for exponent in ('0.45', '-0.52', '17.6', '1e250'):
            run = ('--input=exponent=' + exponent, '--run', '--json')
            raw = {v['basis']: complex(v['re'], v['im'])
                   for v in json.loads(cli(source, *run).stdout)['statevector']}
            actual = {v['basis']: complex(v['re'], v['im'])
                      for v in json.loads(cli(lowered, *run).stdout)['statevector']}
            for basis in raw.keys() | actual.keys():
                self.assertAlmostEqual(raw.get(basis, 0), actual.get(basis, 0), delta=2e-5)

    def test_continuous_powers_of_diagonal_gates_keep_exact_pi_ratios(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input float[64] exponent; qubit[2] q; h q;
pow(exponent) @ U(0,pi/3,pi/5) q[1];
pow(exponent) @ cu(0,pi/3,pi/5,pi/4) q[0],q[1];
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertNotIn('pow(', lowered)
        self.assertIn('if (__qasmviz_rotation_', lowered)
        for exponent in ('0.37', '-0.37', '1e250', '-1e250'):
            run = ('--input=exponent=' + exponent, '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            actual = json.loads(cli(lowered, *run).stdout)['statevector']
            for a, b in zip(raw, actual, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=2e-5)

    def test_continuous_powers_resolve_static_inner_modifiers_in_order(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input float[64] exponent; qubit[2] q; h q;
negctrl @ inv @ pow(exponent) @ pow(2.0) @ U(0,0,3*pi/4) q[0],q[1];
pow(exponent) @ inv @ pow(1.25) @ dcx q[0],q[1];
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertNotIn('pow(', lowered)
        for exponent in ('0.37', '-0.61', '1e250'):
            run = ('--input=exponent=' + exponent, '--run', '--json')
            raw = {v['basis']: complex(v['re'], v['im'])
                   for v in json.loads(cli(source, *run).stdout)['statevector']}
            actual = {v['basis']: complex(v['re'], v['im'])
                      for v in json.loads(cli(lowered, *run).stdout)['statevector']}
            for basis in raw.keys() | actual.keys():
                self.assertAlmostEqual(raw.get(basis, 0), actual.get(basis, 0), delta=2e-5)

    def test_continuous_powers_of_fixed_two_qubit_gates_replay_in_clifford_t(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input float[64] exponent; qubit[2] q;
gate twist a,b { h b; rx(0.37) a; cx a,b; t b; }
x q[0]; h q[1];
pow(exponent) @ dcx q[0],q[1];
pow(exponent) @ twist q[0],q[1];
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertNotIn('pow(', lowered)
        for exponent in ('0.41', '-1.25', '1e250'):
            run = ('--input=exponent=' + exponent, '--run', '--json')
            raw = json.loads(cli(source, *run).stdout)['statevector']
            actual = json.loads(cli(lowered, *run).stdout)['statevector']
            for a, b in zip(raw, actual, strict=True):
                self.assertEqual(a['basis'], b['basis'])
                self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=2e-5)

    def test_continuous_controlled_two_qubit_powers_preserve_both_control_branches(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input float[64] exponent; qubit[3] q;
h q[0]; x q[1]; h q[2];
negctrl @ pow(exponent) @ dcx q[0],q[1],q[2];
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-5', '--max-loop-variants=1', '--dump').stdout
        self.assertNotIn('pow(', lowered)
        for exponent in ('0.41', '-1.25'):
            run = ('--input=exponent=' + exponent, '--run', '--json')
            raw = {v['basis']: complex(v['re'], v['im'])
                   for v in json.loads(cli(source, *run).stdout)['statevector']}
            actual = {v['basis']: complex(v['re'], v['im'])
                      for v in json.loads(cli(lowered, *run).stdout)['statevector']}
            for basis in raw.keys() | actual.keys():
                self.assertAlmostEqual(raw.get(basis, 0), actual.get(basis, 0), delta=1e-5)

    def test_continuous_powers_of_wider_user_unitaries_respect_the_matrix_budget(self):
        if 'Approximate synthesis: available' not in cli('', '--help').stdout:
            self.skipTest('Approximate synthesis is disabled')
        source = HEADER + """input float[64] exponent; qubit[3] q;
gate phase_ladder a,b,c { p(pi/4) a; cp(pi/3) b,c; }
h q; pow(exponent) @ phase_ladder q[0],q[1],q[2];
"""
        lowered = cli(source, '--clifford-t', '--eps=1e-4', '--max-loop-variants=1', '--dump').stdout
        self.assertNotIn('pow(', lowered)
        run = ('--input=exponent=-0.63', '--run', '--json')
        raw = json.loads(cli(source, *run).stdout)['statevector']
        actual = json.loads(cli(lowered, *run).stdout)['statevector']
        for a, b in zip(raw, actual, strict=True):
            self.assertEqual(a['basis'], b['basis'])
            self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']), delta=1e-4)
        limited = cli(source, '--clifford-t', '--max-inline-statements=63', '--dump', check=False)
        self.assertIn('matrix budget', limited.stderr)

    def test_fractional_euler_powers_specialize_a_classical_exponent(self):
        source = HEADER + """qubit[2] q; x q[0]; bit m = measure q[0];
float[64] k = 0.25; if (m) { k = 0.5; }
h q[1]; pow(k) @ U(0,0,pi) q[1];
"""
        for flags in ([], ['--clifford-t']):
            result = json.loads(cli(source, *flags, '--run', '--dump', '--json').stdout)
            state = {v['basis']: complex(v['re'], v['im']) for v in result['run']['statevector']}
            self.assertEqual(set(state), {'10', '11'})
            self.assertAlmostEqual(state['10'], 2 ** -0.5)
            self.assertAlmostEqual(state['11'], 1j * 2 ** -0.5)
            self.assertEqual('pow(' in result['qasm3'], not flags)

    def test_fractional_two_qubit_gate_reuses_nested_power_with_a_runtime_exponent(self):
        source = HEADER + """gate controlled_x a,b { cx a,b; }
gate step a,b { pow(0.5) @ controlled_x a,b; }
qubit[3] q; x q[0]; bit seed = measure q[0]; x q[1];
pow(float(seed)+1.0) @ step q[1],q[2];"""
        result = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertIn('pow(', result['qasm3'])
        state, = result['run']['statevector']
        self.assertEqual(state['basis'], '111')
        self.assertAlmostEqual(state['re'], 1)
        self.assertAlmostEqual(state['im'], 0)

    def test_fractional_diagonal_pair_has_exact_clifford_t_feedback_cost(self):
        source = HEADER + """gate own a,b { cz a,b; }
qubit[3] q; h q[0]; bit seed = measure q[0]; reset q[0];
pow(float(seed)/2.0) @ own q[1],q[2];"""
        result = json.loads(cli(source, '--clifford-t', '--cost', '--dump', '--json').stdout)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 3})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 3, 'denominator': 2})
        self.assertNotIn('pow(', result['qasm3'])

    def test_powered_unitary_matrix_is_limited_by_the_inline_budget(self):
        source = HEADER + """gate own a,b,c,d { cx a,d; }
qubit[4] q; x q[0]; pow(0.5) @ pow(2.0) @ own q[0],q[1],q[2],q[3];"""
        result = cli(source, '--max-inline-statements=100', '--run', check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('powered unitary exceeds the matrix budget', result.stderr)
        result = json.loads(cli(source, '--run', '--json').stdout)
        state, = result['statevector']
        self.assertEqual(state['basis'], '1000')
        self.assertAlmostEqual(state['re'], 1)

    def test_concatenated_guards_preserve_order_and_duplicate_bits(self):
        source = HEADER + """qubit[12] q; h q[0:9]; bit[4] m = measure q[0:3];
if ((m[2:3] ++ m[0] ++ m[2]) == 9) { t q[10]; }
if ((m[0] ++ m[2] ++ m[3]) == 2) { t q[11]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 4})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 8})

    def test_popcount_bit_operations_on_widthless_integers(self):
        source = HEADER + """qubit[10] q; x q[0:2]; bit[10] m = measure q;
output int a; output int b; output int c;
a = popcount(m) & 1; b = popcount(m) | 4; c = popcount(m) ^ 2;
"""
        result = json.loads(cli(source, '--run', '--json').stdout)
        self.assertEqual(result['outputs'], {'a': 1, 'b': 7, 'c': 1})
        source = HEADER + """qubit[11] q; h q[0:9]; bit[4] m = measure q[0:3];
if ((popcount(m) & 3) == 2) { t q[10]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 8})

    def test_wide_popcount_parity_shares_a_single_guard(self):
        source = HEADER + """qubit[258] q; h q[0:255]; bit[256] m = measure q[0:255];
bit odd = popcount(m) % 2;
if (odd) { t q[256]; }
if (popcount(m) & 1) { t q[257]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 5, 'denominator': 2})
        self.assertEqual(report['mcm-count'], {'lower': 256, 'upper': 256})

    def test_masked_parities_share_only_the_selected_terms(self):
        source = HEADER + """qubit[18] q; h q[0:15]; bit[16] m = measure q[0:15];
bit a = popcount(m & 0x101) % 2;
if (a) { t q[16]; }
if (popcount(MASK & m) & 1) { t q[17]; }
"""
        for mask, count, peak in [('0x101', 1, 2), ('0x110', 1, 3), ('0', Fraction(1, 2), 2)]:
            with self.subTest(mask=mask):
                report = json.loads(cli(source.replace('MASK', mask), '--json').stdout)
                for value, expected in ((report['expected-counts']['t-count'], count),
                                        (report['expected-depths']['t-depth'], Fraction(peak, 4))):
                    self.assertEqual(Fraction(value['numerator'], value['denominator']), expected)
                self.assertEqual(report['mcm-count'], {'lower': 16, 'upper': 16})

    def test_even_and_odd_guard_wrappers_are_complementary(self):
        source = HEADER + """qubit[18] q; h q[0:15]; bit[16] m = measure q[0:15];
bool even = 0 == (popcount(m) % 2);
if (even) { t q[16]; }
if (%s) { t q[17]; }
"""
        for expr, peak in [('bool(popcount(m) % 2)', 1), ('!(popcount(m) & 1)', 2),
                           ('mod(popcount(m), 2) != 1', 2), ('1 == popcount(m) % 2', 1)]:
            with self.subTest(expr=expr):
                report = json.loads(cli(source.replace('%s', expr), '--json').stdout)
                self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': peak})

    def test_popcount_parity_cancels_correlated_readouts(self):
        source = HEADER + """qubit[21] q; h q[0:9]; cx q[0:9], q[10:19];
bit[20] m = measure q[0:19];
if (mod(popcount(m[0:19]), 2)) { t q[20]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 0, 'denominator': 1})

    def test_saved_predicate_element_arithmetic_matches_execution(self):
        body = """bit[2] m = measure q[0:1]; bit[2] flags;
flags[1] = m[0] && m[1];
if (flags[1] + 3 == 4) { t q[10]; }
"""
        source = HEADER + 'qubit[11] q; h q[0:9]; ' + body
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 4})
        fixed = HEADER + 'qubit[11] q; x q[0:1]; ' + body + 'output bool hit; hit = flags[1] + 3 == 4;'
        self.assertTrue(json.loads(cli(fixed, '--run', '--json').stdout)['outputs']['hit'])

    def test_partially_measured_register_preserves_the_remaining_bits(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[8] m = "10000001";
m[2] = measure q[2]; m[3] = measure q[3];
m[{1,0}] = "01";
if (m == 134) { t q[10]; }
if (m[7]) { t q[11]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 5, 'denominator': 4})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['mcm-count'], {'lower': 2, 'upper': 2})

    def test_register_copies_snapshot_overlaps_and_saved_predicates(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[10] m = measure q[0:9];
bit[10] saved = m;
saved[0] = m[0] && m[1];
saved[0:9] = saved[9:-1:0];
if (saved[9]) { t q[10]; }
if (saved[0]) { t q[11]; }
if (m[9]) { t q[12]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['mcm-count'], {'lower': 3, 'upper': 3})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 5, 'denominator': 4})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 5, 'denominator': 8})

    def test_masked_checks_preserve_overlap_and_reject_impossible_patterns(self):
        source = HEADER + """qubit[18] q; h q[0:15]; bit[16] m = measure q[0:15];
if ((m & 0x101) == 1) { t q[16]; }
if ((0x300 & m) == %d) { t q[17]; }
"""
        for pattern, count, peak in ((0, 4, 3), (256, 4, 4), (1, 2, 2)):
            with self.subTest(pattern=pattern):
                report = json.loads(cli(source % pattern, '--json').stdout)
                for value, expected in ((report['expected-counts']['t-count'], count),
                                        (report['expected-depths']['t-depth'], peak)):
                    self.assertEqual(Fraction(value['numerator'], value['denominator']), Fraction(expected, 8))

    def test_wide_register_guards_match_joint_patterns(self):
        source = HEADER + """qubit[82] q; h q[0:79]; bit[80] m = measure q[0:79];
if (%s) { t q[80]; } if (m[0]) { t q[81]; }
"""
        for condition, expected in (('int(m) == 1', Fraction(1, 2)),
                                    ('2 == m', Fraction(1, 2) + Fraction(1, 2**80)),
                                    ('m != 0', 1 - Fraction(1, 2**80)),
                                    ('bool(m)', 1 - Fraction(1, 2**80)),
                                    ('!m', Fraction(1, 2) + Fraction(1, 2**80)),
                                    ('m[7:-1:0] == "10000000"', Fraction(1, 2))):
            with self.subTest(condition=condition):
                report = json.loads(cli(source % condition, '--json').stdout)
                value = report['expected-depths']['t-depth']
                self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])), expected)

    def test_readout_guards_use_the_runtime_bit_operations(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[4] m = measure q[0:3];
if (%s) { t q[10]; }
"""
        for condition, hits in (('popcount(m) >= 3', 5), ('popcount(~m) == 2', 6),
                                ('mod(popcount(m), 2) == 1', 8), ('-int(m) < -12', 3),
                                ('rotl(m, 1) == "0010"', 1), ('rotr(m, 1) == m', 2)):
            with self.subTest(condition=condition):
                report = json.loads(cli(source % condition, '--json').stdout)
                for value in (report['expected-counts']['t-count'], report['expected-depths']['t-depth']):
                    self.assertEqual(Fraction(value['numerator'], value['denominator']), Fraction(hits, 16))

    def test_packed_readout_guards_use_selection_order(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[4] m = measure q[0:3];
if (%s) { t q[10]; } if (m[1]) { t q[11]; }
"""
        for condition, count, depth in (('m == "0010"', 9, 8), ('int(m) == 4', 9, 9),
                                        ('m[{1,0}] == "01"', 12, 8), ('m[1:2] == "10"', 12, 12)):
            with self.subTest(condition=condition):
                report = json.loads(cli(source % condition, '--json').stdout)
                for value, expected in ((report['expected-counts']['t-count'], count),
                                        (report['expected-depths']['t-depth'], depth)):
                    self.assertEqual(Fraction(value['numerator'], value['denominator']), Fraction(expected, 16))

    def test_feedback_selects_different_values_or_keeps_the_previous_bit(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[10] m = measure q[0:9];
bit selected = m[2]; %s
if (selected) { t q[10]; }
if (m[1]) { t q[11]; }
"""
        for selection in ('if (m[0]) { selected = m[1]; } else { selected = m[2]; }',
                          'if (m[0]) { selected = m[1]; }',
                          'if (!m[0]) {} else { selected = m[1]; }'):
            with self.subTest(selection=selection):
                report = json.loads(cli(source % selection, '--json').stdout)
                self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
                self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 5, 'denominator': 8})

        update = 'if (m[0] && m[1]) { selected = true; }'
        report = json.loads(cli(source % update, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 9, 'denominator': 8})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})

    def test_compound_feedback_updates_reuse_the_old_destination(self):
        for operation, expected in (('&', 0), ('|', 1), ('^', 1)):
            source = HEADER + f"""qubit[2] q; x q[1]; bit[2] m = measure q;
output bit value; value = m[0] {operation} m[1];
"""
            run = json.loads(cli(source, '--run', '--json').stdout)
            self.assertEqual(int(run['outputs']['value']), expected)

        source = HEADER + """qubit[14] q; h q[0:9]; bit[10] m = measure q[0:9];
bit ready = m[0];
ready &= m[1]; ready |= m[2]; ready ^= m[0];
if (ready) { t q[10]; }
"""
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 3, 'denominator': 8})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 8})
        for update, value in (('ready &= false;', 0), ('ready |= true;', 1)):
            constant = source.replace('ready &= m[1]; ready |= m[2]; ready ^= m[0];', update)
            result = json.loads(cli(constant, '--json').stdout)
            self.assertEqual(result['expected-counts']['t-count'], {'numerator': value, 'denominator': 1})

    def test_saved_boolean_guards_match_inline_conditions(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[10] m = measure q[0:9];
%s
if (%s) { t q[10]; }
if (m[0]) { t q[11]; }
"""
        expression = 'm[0] && !m[1]'
        inline = json.loads(cli(source % ('', expression), '--json').stdout)
        for declaration, name in (('bool ready', 'ready'), ('bit ready', 'ready'),
                                  ('bit[3] flags; flags[2]', 'flags[2]')):
            with self.subTest(declaration=declaration):
                saved = source % (f'{declaration} = {expression};', name)
                report = json.loads(cli(saved, '--json').stdout)
                for key in ('expected-counts', 'expected-depths', 'depth-bounds', 'mcm-count'):
                    self.assertEqual(report[key], inline[key])

    def test_saved_boolean_guard_captures_inputs_and_expires_on_measurement(self):
        source = HEADER + """qubit[14] q; h q[0:9]; bit[10] m = measure q[0:9];
bit ready = m[0] && m[1]; m[0] = measure q[10];
bool saved = !ready || m[2]; ready = measure q[11];
if (saved) { t q[12]; } if (ready) { t q[13]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 7, 'denominator': 8})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 7, 'denominator': 8})

    def test_expected_count_streams_two_readouts_through_integer_guard_arithmetic(self):
        source = HEADER + """qubit[41] q;
for int i in [0:39] { h q[i]; }
bit[40] m = measure q[0:39];
int a = int(m[0]); int b = 2*int(m[1])+1;
if (a+b < 4) { t q[40]; }
bool complement = !m[0];
if (a+int(complement) != 1) { t q[40]; }"""
        result = json.loads(cli(source, '--clifford-t', '--cost', '--json').stdout)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 2})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 11, 'denominator': 4})
        self.assertEqual(result['mcm-count'], {'lower': 2, 'upper': 2})

    def test_signed_z_products_preserve_readout_parity(self):
        source = HEADER + """qubit[14] q; h q[0:10];
cz q[0],q[1]; cz q[0],q[2]; %s h q[0];
bit[3] m = measure q[0:2];
if (m[0] ^ m[1] ^ m[2]) { t q[11]; }
if (m[0] && m[1] && m[2]) { t q[12]; }
"""
        for phase, total, peak in (('', 0, 0), ('z q[0];', 5, 1)):
            with self.subTest(phase=phase):
                report = json.loads(cli(source % phase, '--json').stdout)
                cost = report['expected-counts']['t-count']
                self.assertEqual(Fraction(cost['numerator'], cost['denominator']), Fraction(total, 4))
                self.assertEqual(report['expected-depths']['t-depth'], {'numerator': peak, 'denominator': 1})

    def test_two_readout_guard_does_not_multiply_uncertified_correlated_marginals(self):
        source = HEADER + """qubit[11] q;
for int i in [0:9] { h q[i]; }
cz q[0],q[1]; x q[1]; h q[0];
bit[10] m = measure q[0:9];
if (m[0] != m[1]) { t q[10]; }"""
        result = json.loads(cli(source, '--cost', '--json').stdout)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 1})
        self.assertIsNone(result.get('expected-counts', {}).get('t-count'))
        self.assertNotIn('t-depth', result.get('expected-depths', {}))

    def test_expected_depth_uses_a_joint_distribution_for_overlapping_guards(self):
        source = HEADER + """qubit[12] q;
for int i in [0:9] { h q[i]; }
bit[10] m = measure q[0:9];
if (m[0] && m[1]) { t q[10]; }
if (m[0]) { t q[11]; }"""
        result = json.loads(cli(source, '--clifford-t', '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 5, 'denominator': 2})

    def test_four_readout_guards_keep_expected_cost_and_overlapping_depth_exact(self):
        source = HEADER + """qubit[42] q;
for int i in [0:39] { h q[i]; }
bit[40] m = measure q[0:39];
if (m[0] && m[1] && m[2] && !m[3]) { t q[40]; }
if (m[0]) { t q[41]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 9, 'denominator': 16})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})
        wider = source.replace('&& !m[3]', '&& !m[3] && m[4]')
        result = json.loads(cli(wider, '--clifford-t', '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 17, 'denominator': 32})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})

    def test_wide_feedback_matches_include_complements_and_shared_inputs(self):
        source = HEADER + 'qubit[82] q; h q[0:79]; bit[80] m = measure q[0:79];\n'
        any_set = ' || '.join(f'm[{i}]' for i in range(80))
        all_clear = ' && '.join(f'!m[{i}]' for i in range(80))
        source += f'if ({any_set}) {{ t q[80]; }} if ({all_clear}) {{ t q[81]; t q[81]; }}'
        report = json.loads(cli(source, '--json').stdout)
        expected = 1 + Fraction(1, 2**80)
        for value in (report['expected-counts']['t-count'], report['expected-depths']['t-depth']):
            self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])), expected)
        # A third lane can only win when the first bit is set.
        third = source.replace('qubit[82]', 'qubit[83]') + ' if (m[0]) { t q[82]; t q[82]; t q[82]; }'
        report = json.loads(cli(third, '--json').stdout)
        value = report['expected-depths']['t-depth']
        self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])), expected + 1)

    def test_wide_feedback_matches_respect_redundant_parity_checks(self):
        source = HEADER + """qubit[12] q; h q[0:9]; bit[10] m = measure q[0:9];
bit check = m[0] ^ m[1];
if (m[0] && m[1] && m[2] && m[3] && check) { t q[10]; }
if (m[0] && m[1] && m[2] && m[3] && !check) { t q[11]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 16})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 16})

    def test_equal_and_inverted_basis_readouts_share_one_sample_in_the_stream(self):
        for flip, equality_count in (('', 1), ('x q[1];', 0)):
            with self.subTest(flip=flip):
                source = HEADER + f"""qubit[13] q;
for int i in [2:9] {{ h q[i]; }}
h q[0]; cx q[0],q[1];
bit first = measure q[0];
{flip} bit other = measure q[1];
if (first == other) {{ t q[10]; }}
if (first) {{ t q[11]; }}
if (other) {{ t q[12]; }}"""
                result = json.loads(cli(source, '--cost', '--json').stdout)
                self.assertEqual(result['expected-counts']['t-count'],
                                 {'numerator': 1 + equality_count, 'denominator': 1})
                self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})

    def test_new_basis_label_after_reset_does_not_reuse_an_older_measurement(self):
        source = HEADER + """qubit[11] q;
for int i in [1:9] { h q[i]; }
h q[0]; bit first = measure q[0];
reset q[0];
h q[0]; bit other = measure q[0];
if (first != other) { t q[10]; }"""
        result = json.loads(cli(source, '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})

    def test_sparse_exact_fallback_can_complete_a_partial_streamed_proof(self):
        source = HEADER + """qubit[10000] q;
h q[0]; h q[1]; cz q[0],q[1]; x q[1]; h q[0];
bit[2] m = measure q[0:1];
if (m[0] != m[1]) { t q[9999]; }
"""
        result = json.loads(cli(source, '--cost', '--json').stdout)
        self.assertEqual(result['width'], 10000)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 1})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})

    def test_exact_path_analysis_can_follow_more_than_64_inexpensive_iterations(self):
        source = HEADER + """qubit[1000] q; bit m = measure q[0];
for int i in [1:120] {
    if (i < 120) continue;
    t q[999];
}
"""
        result = json.loads(cli(source, '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})

    def test_execution_uses_actual_iterations_when_the_loop_exits_early(self):
        source = HEADER + 'qubit q; for int i in [0:1000000000000] { x q; break; }'
        result = json.loads(cli(source, '--run', '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['gate-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(result['run']['statevector'][0]['basis'], '1')
        failure = cli(source.replace(' break;', ''), '--run', check=False)
        self.assertIn('execution budget', failure.stderr)

    def test_one_active_wire_has_exact_retry_depth_in_a_wide_register(self):
        source = HEADER + """qubit[10000] q; bit ready = false;
while (!ready) {
    reset q[9999]; h q[9999]; t q[9999];
    ready = measure q[9999];
}
"""
        result = json.loads(cli(source, '--clifford-t', '--cost', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 8, 'denominator': 1})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 2, 'denominator': 1})
        self.assertIsNone(result['depth-bounds']['depth']['upper'])

    def test_real_powers_of_user_defined_phase_gates_follow_feedback(self):
        source = HEADER + """gate own(theta) wire { p(theta) wire; }
qubit[2] q; x q[0]; bit m = measure q[0]; h q[1];
pow(0.5) @ own(pi*int(m)) q[1];
"""
        for flags in ([], ['--clifford-t']):
            result = json.loads(cli(source, *flags, '--run', '--dump', '--json').stdout)
            state = {v['basis']: complex(v['re'], v['im']) for v in result['run']['statevector']}
            self.assertAlmostEqual(state['10'], 2 ** -0.5)
            self.assertAlmostEqual(state['11'], 1j * 2 ** -0.5)
            self.assertEqual('gate own' in result['qasm3'], not flags)
            replay = json.loads(cli(result['qasm3'], '--run', '--json').stdout)
            self.assertEqual(replay, result['run'])

    def test_runtime_integer_powers_repeat_user_gates_and_preserve_phase(self):
        source = HEADER + """gate step c,a { cx c,a; s a; }
qubit[2] q; x q[0]; bit b = measure q[0]; int n = 1 - 2*int(b);
pow(2) @ pow(n) @ step q[0],q[1];
pow(n+1) @ x q[1];"""
        for flags in ([], ['--clifford-t']):
            with self.subTest(flags=flags):
                result = json.loads(cli(source, *flags, '--dump', '--run', '--json').stdout)
                state = result['run']['statevector'][0]
                self.assertEqual(state['basis'], '10')
                self.assertAlmostEqual(state['im'], -1)
                self.assertNotIn('pow(', result['qasm3'])
                replay = json.loads(cli(result['qasm3'], '--run', '--json').stdout)['statevector'][0]
                self.assertEqual(replay['basis'], state['basis'])
                self.assertAlmostEqual(replay['im'], state['im'])

    def test_complex_feedback_and_typed_output_survive_transpilation(self):
        source = HEADER + """def rotate(complex[float[32]] value) -> complex[float[32]] { return value * 2im; }
qubit[2] q; output complex[float[32]] amplitude;
h q[0]; bit m = measure q[0];
if (m) { amplitude = rotate(1 + 2im); } else { amplitude = 1; }
if (imag(amplitude) > 0) { t q[1]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--dump', '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(result['run']['outputs']['amplitude'], {'re': -4, 'im': 2} if result['run']['clbits'] == '1'
                         else {'re': 1, 'im': 0})
        self.assertIn('output complex[float[32]] amplitude;', result['qasm3'])

    def test_complex_literals_arrays_and_math_functions(self):
        source = HEADER + """input complex coefficient;
const complex root = sqrt(-1 + 0im);
array[complex[float[64]], 2] samples = {coefficient, root};
samples[0] *= samples[1];
output complex answer; output float scalar;
answer = samples[0] ** 2;
scalar = real(log(exp(1 + 0im))) + imag(root);
"""
        response = json.loads(cli(source, '--input=coefficient=1+2im', '--run', '--dump', '--json').stdout)
        self.assertAlmostEqual(response['run']['outputs']['answer']['re'], 3)
        self.assertAlmostEqual(response['run']['outputs']['answer']['im'], -4)
        self.assertAlmostEqual(response['run']['outputs']['scalar'], 2)
        replay = json.loads(cli(response['qasm3'], '--run', '--json').stdout)
        self.assertEqual(replay['outputs'], response['run']['outputs'])

        failed = cli(HEADER + 'qubit q; rz(1im) q;', '--clifford-t', check=False)
        self.assertIn('gate angle needs a real value', failed.stderr)

    def test_directives_survive_inlining_and_target_expansion(self):
        source = HEADER + """pragma vendor.payload {unparsed # text // and quotes \"
#pragma legacy.anything=[included data]
@vendor.helper {annotation body}
def step(qubit a) { x a; }
qubit q;
@vendor.call notes: {applied to the whole call}
step(q);
@vendor.rotation arbitrary characters?!
p(pi/4) q;
"""
        result = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--json').stdout)
        output = result['qasm3']
        self.assertIn('pragma vendor.payload {unparsed # text // and quotes "', output)
        self.assertIn('#pragma legacy.anything=[included data]', output)
        self.assertIn('@vendor.helper {annotation body}\n{', output)
        self.assertIn('@vendor.call notes: {applied to the whole call}\n{', output)
        self.assertIn('@vendor.rotation arbitrary characters?!\n{', output)
        self.assertEqual(json.loads(cli(output, '--run', '--json').stdout), result['run'])
        self.assertIn('cannot represent pragmas', cli(source, '--dump2', check=False).stderr)

    def test_annotated_gates_remain_distinct_during_optimization(self):
        source = HEADER + 'qubit q;\n@vendor.first\nx q;\n@vendor.second\nx q;\n'
        result = json.loads(cli(source, '--clifford-t', '--cost', '--dump', '--json').stdout)
        self.assertIn('@vendor.first\n{', result['qasm3'])
        self.assertIn('@vendor.second\n{', result['qasm3'])
        self.assertGreater(result['gate-count']['lower'], 0)

    def test_inlining_checks_qubit_overlap_through_nested_register_aliases(self):
        source = HEADER + """def mark(qubit a, qubit b) { x a; x b; }
def pair(qubit[3] a, qubit[3] b) { mark(a[2], b[1]); }
qubit[6] q;
let view = q[4:-2:0] ++ q[5:-2:1];
pair(view[0:2], view[3:5]);
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual(result['statevector'][0]['basis'], '100100')
        for bad in ('pair(view[0:2], q[0:2]);', 'pair(view[4:-2:0], q[0:2]);', 'mark(q[2], view[1]);'):
            with self.subTest(bad=bad):
                invalid = source.replace('pair(view[0:2], view[3:5]);', bad)
                self.assertIn('overlapping subroutine arguments', cli(invalid, '--dump', check=False).stderr)

    def test_transpilation_specializes_floating_point_feedback_and_iterators(self):
        source = HEADER + """qubit[2] q; x q[1]; h q[0]; bit m = measure q[0];
float[64] phi = (3*int(m)-1)*pi/4;
p(phi) q[1];"""
        report = json.loads(cli(source, '--clifford-t', '--cost', '--run', '--dump', '--json').stdout)
        self.assertIn('phi <=', report['qasm3'])
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        state = report['run']['statevector'][0]
        self.assertAlmostEqual(state['im'], 1 if report['run']['clbits'] == '1' else -2 ** -0.5)

        angles = HEADER + """const array[float[64], 3] angles = {0, pi/4, pi/2};
qubit q; x q; for float[64] theta in angles { p(theta) q; }"""
        report = json.loads(cli(angles, '--clifford-t', '--cost', '--run', '--json').stdout)
        self.assertAlmostEqual(report['run']['statevector'][0]['re'], -2 ** -0.5)
        self.assertAlmostEqual(report['run']['statevector'][0]['im'], 2 ** -0.5)

    def test_two_spellings_of_the_same_physical_qubit_overlap(self):
        source = HEADER + 'def mark(qubit a, qubit b) { x a; x b; } mark($2, $02);'
        self.assertIn('overlapping subroutine arguments', cli(source, '--dump', check=False).stderr)

    def test_local_cliffords_and_swap_cannot_generate_cx(self):
        reply = cli(HEADER + 'qubit q; h q;', '--clifford-t-ext=[h,s,swap]', '--dump', check=False)
        self.assertEqual(reply.returncode, 2)
        self.assertIn('cannot synthesize CX', reply.stderr)

    def test_run_preserves_classical_feedback_and_logical_wire_order(self):
        src = HEADER + """qubit[3] q; bit[2] c; bit d;
x q[0]; c[0]=measure q[0]; for int i in [0:2] { x q[1]; }
if (c == 1) { cx q[1],q[2]; d=measure q[2]; } else { x q[0]; }
if (d) { ccx q[1],q[2],q[0]; ry(pi) q[1]; } else { h q[0]; }"""
        for target in ([], ['--clifford-t'], ['--clifford-t-ext=[s,sx,cz]'],
                       ['--ibm-eagle'], ['--rxx-rx'], ['--tk2'], ['--xxphase-rx'], ['--aqt'],
                       ['--iqm'], ['--quantinuum-h'], ['--google-sqrtiswap'], ['--google-sycamore'],
                       ['--quera-gemini'], ['--ionq-aria'], ['--ionq-forte']):
            report = json.loads(cli(src, *target, '--run', '--json').stdout)
            self.assertEqual(set(report), {'clbits', 'statevector'})
            self.assertEqual(report['clbits'], '101')
            self.assertEqual([entry['basis'] for entry in report['statevector']], ['001'])
            self.assertAlmostEqual(abs(complex(report['statevector'][0]['re'], report['statevector'][0]['im'])), 1)

    def test_optimization_levels_cancel_gates_and_merge_phases(self):
        source = HEADER + """qubit[2] q; bit b;
h q[0]; h q[1]; h q[0]; h q[1];
t q[0]; t q[0];
h q[1]; h q[1];
h q[0]; b = measure q[0]; h q[0];"""
        counts = []
        for level in range(4):
            result = json.loads(cli(source, '--clifford-t', '--opt', str(level), '--cost', '--dump', '--json').stdout)
            counts.append((result['gate-count']['upper'], result['t-count']['upper']))
            self.assertIn('h q[0]; b = measure q[0]; h q[0];', result['qasm3'])
        self.assertEqual(counts, [(10, 2), (8, 2), (4, 2), (3, 0)])

    def test_clifford_t_folds_phases_on_matching_parities(self):
        gadget = """x q[1]; p(0.7853981633974483) q[1]; cx q[0],q[1]; p(-0.7853981633974483) q[1];
x q[1]; p(0.7853981633974483) q[1]; cx q[0],q[1]; p(-0.7853981633974483) q[1];"""
        cases = (
            (gadget, 4, 0),
            ('t q[1]; x q[1]; t q[1];', 2, 0),
            ('t q[1]; cx q[0],q[1]; tdg q[1];', 2, 2),
            ('t q[1]; x q[1]; barrier q[1]; t q[1];', 2, 2),
        )
        for gates, original, optimized in cases:
            with self.subTest(gates=gates):
                source = HEADER + 'qubit[2] q; h q; ' + gates
                args = ('--clifford-t', '--cost', '--run', '--json')
                before = json.loads(cli(source, *args, '--opt=0').stdout)
                after = json.loads(cli(source, *args, '--opt=3').stdout)
                for result, count in ((before, original), (after, optimized)):
                    self.assertEqual(result['t-count'], {'lower': count, 'upper': count})
                    self.assertEqual(result['t-depth'], count)
                before_state = before['run']['statevector']
                after_state = after['run']['statevector']
                self.assertEqual([entry['basis'] for entry in before_state], [entry['basis'] for entry in after_state])
                for expected, actual in zip(before_state, after_state):
                    self.assertAlmostEqual(expected['re'], actual['re'], places=12)
                    self.assertAlmostEqual(expected['im'], actual['im'], places=12)

    def test_t_phase_folds_follow_wire_history_across_disjoint_gates(self):
        spectators = ' '.join(f'z q[{wire}];' for wire in range(2, 16))
        cases = (
            ('t q[0];', 'tdg q[0];', 2, 0),
            ('t q[0]; x q[0];', 't q[0];', 2, 0),
            ('t q[0]; cx q[1],q[0]; t q[0];', 'cx q[1],q[0]; tdg q[0];', 3, 1),
            ('t q[0];', 'cx q[1],q[0]; tdg q[0];', 2, 2),
        )
        for start, end, original, optimized in cases:
            with self.subTest(start=start, end=end):
                source = HEADER + f'qubit[16] q; h q[0]; h q[1]; {start} {spectators} {end}'
                args = ('--clifford-t', '--cost', '--run', '--json')
                before = json.loads(cli(source, *args, '--opt=0').stdout)
                after = json.loads(cli(source, *args, '--opt=3').stdout)
                for result, count in ((before, original), (after, optimized)):
                    self.assertEqual(result['t-count'], {'lower': count, 'upper': count})
                    self.assertEqual(result['t-depth'], count)
                before_state = before['run']['statevector']
                after_state = after['run']['statevector']
                self.assertEqual([entry['basis'] for entry in before_state], [entry['basis'] for entry in after_state])
                for expected, actual in zip(before_state, after_state):
                    self.assertAlmostEqual(expected['re'], actual['re'], places=12)
                    self.assertAlmostEqual(expected['im'], actual['im'], places=12)

    def test_swap_prepass_preserves_feedback_and_final_wire_order(self):
        source = HEADER + """qubit[3] q; bit b;
x q[0]; b = measure q[0]; if (b) { x q[1]; }
swap q[0], q[2]; swap q[1], q[2];"""
        optimized = json.loads(cli(source, '--dump', '--run', '--cost', '--json').stdout)
        original = json.loads(cli(source, '--no-cancel-swaps', '--dump', '--run', '--cost', '--json').stdout)
        self.assertIn('measure q[1]', optimized['qasm3'])
        self.assertNotIn('swap ', optimized['qasm3'])
        self.assertEqual(optimized['run'], original['run'])
        self.assertEqual(optimized['run']['clbits'], '1')
        self.assertEqual([entry['basis'] for entry in optimized['run']['statevector']], ['011'])
        self.assertEqual(original['gate-counts']['swap'], {'lower': 2, 'upper': 2})

    def test_swap_prepass_keeps_broadcasts_it_cannot_relabel(self):
        source = HEADER + 'qubit[2] q; h q; swap q[0],q[1];'
        self.assertIn('swap', cli(source, '--dump').stdout)

    def test_run_accounts_for_measurement_projection_and_global_phase(self):
        src = HEADER + """qubit[2] q; bit b; h q[0]; cx q[0],q[1]; b=measure q[0];
if(b){reset q[0]; x q[1];} gphase(pi/2);"""
        report = json.loads(cli(src, '--clifford-t', '--run', '--dump', '--cost', '--json').stdout)
        [state] = report['run']['statevector']
        self.assertEqual(state['basis'], '00')
        self.assertAlmostEqual(state['re'], 0)
        self.assertAlmostEqual(state['im'], 1)
        self.assertEqual(report['measurements'], {'lower': 1, 'upper': 1})

    def test_fez_feedback_retains_physical_addresses(self):
        if 'FakeFez routing: available' not in cli('', '--help').stdout:
            unavailable = cli(HEADER + 'qubit q; h q;', '--fez', check=False)
            self.assertIn('qiskit-ibm-runtime submodule', unavailable.stderr)
            return
        source = HEADER + """qubit[16] a; qubit b; bit m;
x a[0]; m=measure a[0]; if(m){cx a[0],b; reset a[0];}"""
        out = json.loads(cli(source, '--fez', '--dump', '--dump2', '--cost', '--run', '--json').stdout)
        self.assertEqual(out['width'], 156)
        self.assertIn('qubit[139] qv_routing;', out['qasm3'])
        self.assertIn('qreg q[156];', out['qasm2'])
        self.assertEqual(out['run']['clbits'], '1')
        self.assertEqual([entry['basis'] for entry in out['run']['statevector']], ['0'*16 + '1' + '0'*139])
        self.assertIn('FakeFez has 156 qubits', cli(HEADER + 'qubit[157] q;', '--fez', check=False).stderr)

    def test_physical_labels_are_preserved_and_simulated_by_address(self):
        source = HEADER + """bit m; x $8; m = measure $8;
if (m) { cx $8,$2; }"""
        report = json.loads(cli(source, '--clifford-t', '--show', '--dump', '--cost', '--run', '--json').stdout)
        self.assertEqual(report['width'], 9)
        self.assertIn('$8:', report['diagram'])
        self.assertIn('cx $8, $2;', report['qasm3'])
        self.assertEqual(report['run']['statevector'][0]['basis'], '001000001')
        bad = cli(HEADER + 'let alias = $1;', check=False)
        self.assertIn('physical qubit cannot be aliased', bad.stderr)

        mixed = cli(HEADER + 'qubit q; x $3; cx $3,q;', '--run', '--json')
        self.assertEqual(json.loads(mixed.stdout)['statevector'][0]['basis'], '00011')

        if 'FakeFez routing: available' in cli('', '--help').stdout:
            selected = json.loads(cli(source, '--fez', '--dump', '--run', '--cost', '--json').stdout)
            self.assertEqual(selected['width'], 156)
            self.assertIn('measure $8', selected['qasm3'])
            self.assertNotIn('qubit[', selected['qasm3'])
            self.assertEqual(selected['run']['statevector'][0]['basis'], '001000001' + '0'*147)

    def test_native_simulation_runs_the_measurement_based_subroutine_fixture(self):
        source = (ROOT / 'tests/circuits/mbu-subroutines.qasm').read_text()
        for flags in ([], ['--clifford-t']):
            out = json.loads(cli(source, *flags, '--run', '--json').stdout)
            self.assertEqual([state['basis'] for state in out['statevector']], ['11000000000'])

    def test_older_split_subroutine_call_syntax_inlines_like_parenthesized_calls(self):
        source = HEADER + """def prepare(qubit[2] pair) { x pair[0]; }
def mark(int turn, qubit wire) { if (turn == 2) t wire; }
qubit[2] q;
prepare q;
mark(2) q[0];
"""
        flags = ('--clifford-t', '--run', '--dump', '--cost', '--json')
        split = json.loads(cli(source, *flags).stdout)
        direct = source.replace('prepare q;', 'prepare(q);').replace('mark(2) q[0];', 'mark(2,q[0]);')
        self.assertEqual(split, json.loads(cli(direct, *flags).stdout))
        invalid = source.replace('prepare q;', 'inv @ prepare q;')
        self.assertIn('subroutine call cannot use gate modifiers', cli(invalid, '--dump', check=False).stderr)

    def test_reference_grammar_quotes_postfix_register_widths_and_switch_defaults(self):
        source = """OPENQASM 3.1;
include 'stdgates.inc';
defcalgrammar 'openpulse';
def apply(qreg wires[2], creg flags[2]) {
    switch (int(flags[0])) {
        default { x wires[0]; }
        case 1 { x wires[1]; }
    }
    switch (0) { default { t wires[0]; } }
    switch (0) {}
}
qubit[2] q; bit[2] flags = "00";
apply(q, flags);
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--cost', '--json').stdout)
        self.assertEqual(result['run']['statevector'][0]['basis'], '10')
        self.assertEqual(result['t-count'], {'lower': 1, 'upper': 1})
        default_only = HEADER + 'input int selector; qubit q; switch (selector) { default { t q; } }'
        result = json.loads(cli(default_only, '--cost', '--json').stdout)
        self.assertEqual(result['t-count'], {'lower': 1, 'upper': 1})
        duplicate = default_only.replace('t q; }', 't q; } default {}')
        self.assertIn('duplicate switch default', cli(duplicate, '--dump', check=False).stderr)

    def test_number_tokens_and_reserved_identifiers_use_reference_grammar_rules(self):
        for literal in ('3__4', '3_4_', '0b123', '0B123', '0o789', '0x12g', '0X12g', '4.2e_3'):
            with self.subTest(literal=literal):
                error = cli(HEADER + literal + ';', '--dump', check=False)
                self.assertRegex(error.stderr, r'digit|separator')
        for name in ('int', 'def', 'input'):
            with self.subTest(name=name):
                self.assertIn('expected an identifier', cli(HEADER + f'int[8] {name};', '--dump', check=False).stderr)
        result = cli(HEADER + 'output int[16] total; total = 0b10_10 + 0o7_1 + 0xA_F;', '--run', '--json')
        self.assertEqual(json.loads(result.stdout)['outputs']['total'], 242)

    def test_rejects_invalid_declaration_forms_during_parsing(self):
        for source, diagnostic in [
            ('const int absent;', 'const declaration requires an initializer'),
            ('bool[4] wrong;', 'bool does not have a width'),
            ('array[int[8],2] values = 2 * {3,4};', 'array initializer cannot be used'),
            ('bit[2] pattern = "0__1";', 'invalid bitstring literal'),
        ]:
            with self.subTest(source=source):
                self.assertIn(diagnostic, cli(HEADER + source, '--dump', check=False).stderr)

    def test_timing_constraints_survive_lowering_without_changing_the_ideal_state(self):
        source = """OPENQASM 3.1; include "stdgates.inc";
qubit[2] q; output duration programmed;
const duration slot = 1.25us + 250ns;
stretch wait;
programmed = slot;
box[2us] {
    x q[0];
    delay[slot] q[0];
    nop q[1];
    delay[wait] q[1];
}
delay[durationof({ x q[0]; })] q[0];
"""
        output = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--show', '--cost', '--json').stdout)
        self.assertIn('box[2us]', output['qasm3'])
        self.assertIn('delay[durationof(', output['qasm3'])
        self.assertIn('Delay(slot)', output['diagram'])
        self.assertEqual(output['delays'], {'lower': 3, 'upper': 3})
        self.assertEqual(output['run']['outputs']['programmed'],
                         {'unit': 'ns', 'value': {'numerator': 1500, 'denominator': 1}})
        self.assertEqual([entry['basis'] for entry in output['run']['statevector']], ['10'])
        no_qasm2 = cli(HEADER + 'qubit q; delay[10ns] q;', '--dump2', check=False)
        self.assertIn('timing constraints', no_qasm2.stderr)
        failure = cli(HEADER + 'qubit q; delay[-0.01ns] q;', check=False)
        self.assertIn('nonnegative duration', failure.stderr)

    def test_extern_declarations_are_preserved_and_bounds_stay_conservative(self):
        source = HEADER + """extern choose(int[16]) -> bool;
def pick(int v) -> bool { return choose(v); }
qubit q; bool take = pick(3); if (take) { t q; }"""
        report = json.loads(cli(source, '--clifford-t', '--dump', '--cost', '--json').stdout)
        self.assertIn('extern choose(int[16]) -> bool;', report['qasm3'])
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
        self.assertIn('requires a host implementation', cli(source, '--run', check=False).stderr)

    @unittest.skipUnless(sys.platform.startswith('linux') and which('cc'), 'requires a C shared library')
    def test_host_library_executes_typed_externs_with_quantum_feedback(self):
        plugin = r"""
#include "qasmviz_host.h"
#include <stdio.h>
#include <string.h>

int qasmviz_host_call_v1(const char *name, const char *args, const char **reply, size_t *size) {
    static int calls;
    static char integer[32];
    if (strcmp(name, "advance") == 0) {
        snprintf(integer, sizeof integer, "%d", ++calls);
        *reply = integer;
    } else if (strcmp(name, "flip") == 0 && strcmp(args, "[1,\"0010\"]") == 0) {
        *reply = "true";
    } else if (strcmp(name, "rotation") == 0) {
        ++calls;
        *reply = "\"1000\"";
    } else if (strcmp(name, "enable") == 0) {
        ++calls;
        *reply = "1";
    } else if (strcmp(name, "record") == 0 && strcmp(args, "[1]") == 0) {
        ++calls;
        *reply = "null";
    } else return 1;
    *size = strlen(*reply);
    return 0;
}
"""
        source = HEADER + """extern advance -> int[16];
extern flip(int[16], bit[4]) -> bool;
extern rotation() -> angle[4];
extern record(int[16]);
output int[16] attempts;
qubit[2] q;
int[16] mark = advance();
if (flip(mark, "0010")) { x q[1]; t q[1]; }
rx(rotation()) q[0];
if (false && advance() > 0) { x q[1]; }
record(mark); attempts = advance();
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            report = json.loads(cli(source, host, '--run', '--cost', '--json').stdout)
            self.assertEqual(report['run']['outputs']['attempts'], 4)
            state, = report['run']['statevector']
            self.assertEqual(state['basis'], '11')
            self.assertAlmostEqual(complex(state['re'], state['im']), (1-1j) / 2**0.5)
            self.assertEqual(report['t-count'], {'lower': 0, 'upper': None})
            invalid = cli(HEADER + 'extern advance -> bool; output bool b; b = advance();',
                          host, '--run', check=False)
            self.assertIn('outside its declared type', invalid.stderr)
            phase = HEADER + """extern enable -> bit; extern advance -> int;
output int attempts; qubit q; x q;
p(int(enable())*pi/4) q;
attempts = advance();
"""
            lowered = json.loads(cli(phase, host, '--clifford-t', '--cost', '--run', '--dump', '--json').stdout)
            self.assertEqual(lowered['qasm3'].count('enable()'), 1)
            self.assertEqual(lowered['t-count'], {'lower': 0, 'upper': 1})
            self.assertEqual(lowered['run']['outputs']['attempts'], 2)
            state, = lowered['run']['statevector']
            self.assertAlmostEqual(complex(state['re'], state['im']), (1+1j) / 2**0.5)

    @unittest.skipUnless(sys.platform.startswith('linux') and which('cc'), 'requires a C shared library')
    def test_host_array_views_write_back_only_to_the_borrowed_cells(self):
        plugin = r"""
#include "qasmviz_host.h"
#include <string.h>

int qasmviz_host_call_v1(const char *name, const char *args, const char **reply, size_t *size) {
    if (strcmp(name, "combine") != 0 || !strstr(args, "[5,6]") || !strstr(args, "[1,2]")) return 1;
    *reply = "{\"result\":null,\"updates\":[[8,9],null]}";
    *size = strlen(*reply);
    return 0;
}
"""
        source = HEADER + """extern combine(mutable array[int[8], #dim=1], readonly array[int[8],2]);
qubit q;
output array[int[8],2,3] table;
array[int[8],2,3] backup;
table = {{1,2,3},{4,5,6}};
backup = table;
x q; bit selected = measure q; reset q;
combine(table[int(selected),1:2], table[0,0:1]);
if (table[1,1] == 8 && backup[1,1] == 5) { x q; t q; }
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            report = json.loads(cli(source, host, '--run', '--cost', '--json').stdout)
            self.assertEqual(report['run']['outputs']['table'], [[1, 2, 3], [4, 8, 9]])
            self.assertEqual(report['run']['statevector'][0]['basis'], '1')
            self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
            self.assertNotIn('t-count', report.get('expected-counts', {}))
            overlapping = (source.replace('readonly array', 'mutable array')
                           .replace('table[0,0:1]', 'table[1,0:1]'))
            self.assertIn('overlapping mutable extern array arguments',
                          cli(overlapping, host, '--run', check=False).stderr)
            wrong_shape = source.replace('table[0,0:1]', 'table[0,0:2]')
            self.assertIn('wrong shape or rank', cli(wrong_shape, '--dump', check=False).stderr)

    def test_calibration_bodies_are_preserved_as_opaque_source(self):
        source = HEADER + """defcalgrammar "openpulse";
defcal calibrated_x $0 {
    play(drive, waveform({0.1, 0.2}));
    // A brace in this comment is not the end of the body: }
}
calibrated_x $0;
"""
        report = json.loads(cli(source, '--dump', '--cost', '--json').stdout)
        self.assertEqual(report['qasm3'], source)
        self.assertEqual(report['gate-counts']['calibrated_x'], {'lower': 1, 'upper': 1})
        self.assertIsNone(report['t-count']['upper'])
        self.assertIn('requires its pulse backend', cli(source, '--clifford-t', '--dump', check=False).stderr)
        self.assertIn('unterminated calibration', cli(HEADER + 'cal { play(signal);', check=False).stderr)

    def test_opaque_calibration_tokens_need_not_be_openpulse_strings(self):
        source = HEADER + '''defcalgrammar "device";
defcal rotate(angle[20] theta) $0 { marker(") { nested } }
h $0;
'''
        report = json.loads(cli(source, '--dump', '--cost', '--json').stdout)
        self.assertEqual(report['qasm3'], source)
        self.assertEqual(report['gate-counts']['h'], {'lower': 1, 'upper': 1})

    def test_pulse_only_calls_match_calibration_operands_and_parameter_patterns(self):
        definitions = HEADER + """defcalgrammar "device";
defcal set_drive(angle[20] theta) $0 { play(port0, theta); }
defcal set_drive(float[64](pi/2)) $1 { play(port1, 0.5); }
defcal capture(float duration_value) $1 -> complex[float[32]] { return acquire(duration_value); }
"""
        source = definitions + ('set_drive(pi/4) $0; set_drive(pi/2) $1; '
                                'complex[float[32]] signal = capture(0.25) $1;')
        report = json.loads(cli(source, '--dump', '--cost', '--json').stdout)
        self.assertEqual(report['qasm3'], source)
        self.assertEqual(report['gate-counts']['set_drive'], {'lower': 2, 'upper': 2})
        self.assertEqual(report['measurements'], {'lower': 1, 'upper': 1})
        for invalid in ('set_drive(pi/4) $1;', 'set_drive(pi/2) $2;', 'set_drive $0;'):
            failed = cli(definitions + invalid, '--dump', check=False)
            self.assertEqual(failed.returncode, 2)
            self.assertIn('no calibration matches', failed.stderr)
        wrong_readout = cli(definitions + 'complex[float[32]] signal = capture(0.25) $0;', '--dump', check=False)
        self.assertIn('undefined value-returning calibration', wrong_readout.stderr)
        malformed = cli(HEADER + 'defcal pulse(angle) $0 {}', '--dump', check=False)
        self.assertIn('expected an identifier', malformed.stderr)

    def test_calibration_result_type_uses_the_most_specific_matching_signature(self):
        definitions = HEADER + """defcalgrammar "openpulse";
defcal sample(angle theta) q -> bit { return capture_v1(q); }
defcal sample(angle theta) $0 -> int[32] { return capture_v2(drive); }
defcal sample(pi/2) $0 -> complex[float[32]] { return capture_v3(drive); }
"""
        source = definitions + """bit general = sample(pi/2) $7;
int[32] selected = sample(pi/4) $0;
complex[float[32]] iq = sample(pi/2) $0;
int[32] flags; flags[3] = sample(pi/2) $7;
"""
        result = json.loads(cli(source, '--dump', '--cost', '--json').stdout)
        self.assertEqual(result['qasm3'], source)
        self.assertEqual(result['measurements'], {'lower': 4, 'upper': 4})
        for invalid in ('bit general = sample(pi/4) $0;', 'int[32] wrong = sample(pi/2) $0;'):
            failed = cli(definitions + invalid, '--dump', check=False)
            self.assertEqual(failed.returncode, 2)
            self.assertIn('must match its calibration return type', failed.stderr)

    def test_host_pulse_models_simulate_the_selected_gate_calibration(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char identity[] = "{\"unitary\":null}";
    static const char flip[] = "{\"unitary\":[[{\"re\":0,\"im\":0},{\"re\":1,\"im\":0}],"
                                "[{\"re\":1,\"im\":0},{\"re\":0,\"im\":0}]]}";
    static const char invalid[] = "{\"unitary\":[[{\"re\":2,\"im\":0},{\"re\":0,\"im\":0}],"
                                   "[{\"re\":0,\"im\":0},{\"re\":2,\"im\":0}]]}";
    if (!strstr(context, "\"qubits\"") || !strstr(context, "\"arguments\"")) return 1;
    *reply = !strcmp(name, "bad_gate") ? invalid : strstr(context, "special_case") ? flip : identity;
    *size = strlen(*reply);
    return 0;
}
'''
        definitions = HEADER + """defcalgrammar "openpulse";
defcal pulse_gate(angle amplitude) $0 { generic_case(); }
defcal pulse_gate(pi/2) $0 { special_case(); }
defcal bad_gate $0 {}
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            source = definitions + """input float[64] turn;
bit observed; pulse_gate(turn) $0; observed = measure $0;
"""
            for turn, expected in (('pi/4', '0'), ('pi/2', '1')):
                reply = cli(source, host, '--input=turn=' + turn, '--run', '--json', check=False)
                self.assertEqual(reply.returncode, 0, reply.stderr)
                result = json.loads(reply.stdout)
                self.assertEqual(result['clbits'], expected)
                self.assertEqual(result['statevector'][0]['basis'], expected)
            failed = cli(definitions + 'bad_gate $0;', host, '--run', check=False)
            self.assertIn('pulse model matrix is not unitary', failed.stderr)

    def test_host_unitary_models_lower_static_pulse_calls_in_dynamic_circuits(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char phase[] = "{\"unitary\":[[{\"re\":1,\"im\":0},{\"re\":0,\"im\":0}],"
                                         "[{\"re\":0,\"im\":0},{\"re\":0,\"im\":1}]]}";
    static const char invalid[] = "{\"unitary\":[[{\"re\":2,\"im\":0},{\"re\":0,\"im\":0}],"
                                           "[{\"re\":0,\"im\":0},{\"re\":1,\"im\":0}]]}";
    if (!strstr(context, "\"qubits\":[1]") || !strstr(context, "phase_variant")) return 1;
    if (!strstr(context, "\"kind\":\"gate\"") && !strstr(context, "\"kind\":\"unitary\"")) return 2;
    *reply = !strcmp(name, "bad_phase") ? invalid : phase;
    *size = strlen(*reply);
    return 0;
}
'''
        source = HEADER + """defcalgrammar "device";
defcal shift(pi/2) $1 { phase_variant(); }
defcal bad_phase(pi/2) $1 { phase_variant(); }
x $0; bit m = measure $0; h $1;
if (m) { shift(pi/2)[5ns] $1; }
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            expected = json.loads(cli(source, host, '--run', '--json').stdout)
            for target in ('--clifford-t', '--cx-u'):
                with self.subTest(target=target):
                    report = json.loads(cli(source, host, target, '--dump', '--cost', '--json').stdout)
                    self.assertNotIn('shift', report['gate-counts'])
                    self.assertIn('box[5ns]', report['qasm3'])
                    lowered = json.loads(cli(report['qasm3'], '--run', '--json').stdout)
                    for a, b in zip(expected['statevector'], lowered['statevector'], strict=True):
                        self.assertEqual(a['basis'], b['basis'])
                        self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))
            bad = cli(source.replace('{ shift(', '{ bad_phase('), host, '--clifford-t', '--dump', check=False)
            self.assertIn('pulse model matrix is not unitary', bad.stderr)

    def test_host_unitary_lowering_specializes_measurement_selected_calibrations(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char identity[] = "{\"unitary\":null}";
    static const char phase[] = "{\"unitary\":[[{\"re\":1,\"im\":0},{\"re\":0,\"im\":0}],"
                         "[{\"re\":0,\"im\":0},{\"re\":0.7071067811865476,\"im\":0.7071067811865476}]]}";
    if (strcmp(name, "shift")) return 1;
    if (strstr(context, "identity_variant")) *reply = identity;
    else if (strstr(context, "phase_variant")) *reply = phase;
    else return 2;
    *size = strlen(*reply);
    return 0;
}
'''
        source = HEADER + """defcalgrammar "device";
defcal shift(0) $1 { identity_variant(); }
defcal shift(1) $1 { phase_variant(); }
input bool flip;
if (flip) { x $0; }
bit m = measure $0; h $1;
shift(int(m)) $1;
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            report = json.loads(cli(source, host, '--clifford-t', '--dump', '--cost', '--json').stdout)
            self.assertIn('if (m)', report['qasm3'])
            self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
            for flip in ('true', 'false'):
                args = ('--input=flip=' + flip, '--run', '--json')
                expected = json.loads(cli(source, host, *args).stdout)
                lowered = json.loads(cli(report['qasm3'], *args).stdout)
                for a, b in zip(expected['statevector'], lowered['statevector'], strict=True):
                    self.assertEqual(a['basis'], b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_host_models_lower_named_typed_readouts(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    if (!strstr(context, "\"kind\":\"readout\"") && !strstr(context, "\"kind\":\"readout-lowering\"")) return 1;
    if (!strcmp(name, "score_readout")) {
        *reply = "{\"unitary\":[[{\"re\":0,\"im\":0},{\"re\":1,\"im\":0}],"
                 "[{\"re\":1,\"im\":0},{\"re\":0,\"im\":0}]],"
                 "\"measurement\":{\"operand\":0,\"zero\":-5,\"one\":3}}";
    } else if (!strcmp(name, "signal_readout")) {
        *reply = "{\"unitary\":null,\"measurement\":{\"operand\":1,"
                 "\"zero\":{\"re\":1,\"im\":-0.5},\"one\":{\"re\":-3,\"im\":0.25}}}";
    } else if (!strcmp(name, "flag_readout")) {
        *reply = "{\"unitary\":null,\"result\":true}";
    } else {
        *reply = "{\"unitary\":null,\"measurement\":{\"operand\":0,\"zero\":\"01\",\"one\":\"10\"}}";
    }
    *size = strlen(*reply);
    return 0;
}
'''
        source = HEADER + """defcalgrammar "device";
defcal score_readout $0 -> int[8] {}
defcal signal_readout $2, $1 -> complex[float[32]] {}
defcal flag_readout $0 -> bool {}
input bool flip;
output int[16] score;
output complex[float[32]] signal;
output bool flag;
if (flip) { x $0; x $1; }
int[8] sampled = score_readout $0;
score = sampled + 2;
signal_readout $2, $1 -> signal;
flag = flag_readout $0;
if (flag && (score < 0 || imag(signal) < 0.0)) { t $2; x $2; }
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            for target in ('--clifford-t', '--cx-u'):
                report = json.loads(cli(source, host, target, '--dump', '--cost', '--json').stdout)
                self.assertEqual(report['measurements'], {'lower': 2, 'upper': 2})
                self.assertIn('measure $1', report['qasm3'])
                self.assertNotIn('sampled = score_readout', report['qasm3'])
                for flip in ('true', 'false'):
                    args = ('--input=flip=' + flip, '--run', '--json')
                    expected = json.loads(cli(source, host, *args).stdout)
                    lowered = json.loads(cli(report['qasm3'], *args).stdout)
                    self.assertEqual(lowered['outputs'], expected['outputs'])
                    for a, b in zip(expected['statevector'], lowered['statevector'], strict=True):
                        self.assertEqual(a['basis'], b['basis'])
                        self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))
            broadcast = HEADER + '''defcal read_pair q -> bit[2] {}
qubit[2] q; output bit[4] b; x q[1]; b = read_pair q;
'''
            expected = json.loads(cli(broadcast, host, '--run', '--json').stdout)
            lowered = cli(broadcast, host, '--clifford-t', '--dump').stdout
            actual = json.loads(cli(lowered, '--run', '--json').stdout)
            self.assertEqual(actual['outputs'], expected['outputs'])
            self.assertEqual(actual['outputs'], {'b': '1001'})

    def test_host_readout_lowering_specializes_bounded_feedback_arguments(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    if (strstr(context, "offset_zero")) *reply = "{\"unitary\":null,\"result\":4}";
    else if (strstr(context, "offset_three")) *reply = "{\"unitary\":null,\"result\":-3}";
    else return 1;
    *size = strlen(*reply);
    return 0;
}
'''
        source = HEADER + """defcal read_offset(0) $1 -> int[8] { offset_zero(); }
defcal read_offset(3) $1 -> int[8] { offset_three(); }
input bool flip;
output int[8] result;
if (flip) { x $0; }
bit m = measure $0;
int[64] selector = 3 * int(m);
@native.test retained
int[8] sample = read_offset(selector) $1;
result = sample;
if (result < 0) { t $1; x $1; }
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            args = (host, '--clifford-t', '--dump')
            lowered = cli(source, *args, '--max-loop-variants=2').stdout
            self.assertIn('@native.test retained\nint[8] sample = ', lowered)
            self.assertNotIn('read_offset(selector)', lowered)
            limited = cli(source, *args, '--max-loop-variants=1', check=False)
            self.assertIn('exceeds --max-loop-variants', limited.stderr)
            for flip in ('true', 'false'):
                run = ('--input=flip=' + flip, '--run', '--json')
                expected = json.loads(cli(source, host, *run).stdout)
                actual = json.loads(cli(lowered, *run).stdout)
                self.assertEqual(actual['outputs'], expected['outputs'])
                for a, b in zip(actual['statevector'], expected['statevector'], strict=True):
                    self.assertEqual(a['basis'], b['basis'])
                    self.assertAlmostEqual(complex(a['re'], a['im']), complex(b['re'], b['im']))

    def test_host_pulse_models_return_typed_readouts_and_feed_back(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char iq[] = "{\"unitary\":null,\"measurement\":{\"operand\":0,"
                              "\"zero\":{\"re\":1,\"im\":-0.5},\"one\":{\"re\":1,\"im\":0.5}}}";
    static const char bit[] = "{\"unitary\":null,\"measurement\":{\"operand\":0,\"zero\":0,\"one\":1}}";
    static const char constant[] = "{\"unitary\":null,\"result\":7}";
    if (strcmp(name, "measure")) *reply = constant;
    else *reply = strstr(context, "iq_capture") ? iq : bit;
    *size = strlen(*reply);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            source = HEADER + """defcalgrammar "openpulse";
defcal measure $0 -> complex[float[32]] { return iq_capture(); }
defcal read_score $0 -> int[16] { return 7; }
output complex[float[32]] signal; output int[16] score;
x $0; signal = measure $0; score = read_score $0;
if (imag(signal)>0.0 && score==7) { x $1; }
"""
            reply = cli(source, host, '--run', '--json', check=False)
            self.assertEqual(reply.returncode, 0, reply.stderr)
            report = json.loads(reply.stdout)
            self.assertEqual(report['outputs'], {'signal': {'re': 1, 'im': 0.5}, 'score': 7})
            self.assertEqual(report['statevector'][0]['basis'], '11')
            broadcast = HEADER + """defcal measure q -> bit { return bit_capture(q); }
qubit[2] q; output bit[2] outcome; x q[0]; outcome = measure q;
"""
            report = json.loads(cli(broadcast, host, '--run', '--json').stdout)
            self.assertEqual(report['outputs'], {'outcome': '01'})

    def test_inline_calibration_models_update_mutable_captures_and_quantum_state(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char read[] = "{\"unitary\":null,\"updates\":{\"answer\":7}}";
    static const char flip[] = "{\"qubits\":[0],\"unitary\":[[{\"re\":0,\"im\":0},{\"re\":1,\"im\":0}],"
                                "[{\"re\":1,\"im\":0},{\"re\":0,\"im\":0}]]}";
    static const char invalid[] = "{\"unitary\":null,\"updates\":{\"offset\":42}}";
    if (strcmp(name, "cal") || !strstr(context, "\"captures\"")) return 1;
    *reply = strstr(context, "try_write_input") ? invalid : strstr(context, "waveform_flip") ? flip : read;
    *size = strlen(*reply);
    return 0;
}
'''
        source = HEADER + """defcalgrammar "openpulse";
input int[16] offset; output int[16] answer; qubit q;
cal { read_signal(offset, answer); }
if (answer == offset+3) { x q; }
cal { waveform_flip(q); }
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            run = (host, '--input=offset=4', '--run', '--json')
            result = json.loads(cli(source, *run).stdout)
            self.assertEqual(result['outputs'], {'answer': 7})
            self.assertEqual(result['statevector'][0]['basis'], '0')
            forbidden = cli(source + 'cal { try_write_input(); }', *run, check=False)
            self.assertIn('pulse model cannot write capture offset', forbidden.stderr)

    def test_durationof_queries_host_pulse_models_for_calibrated_timing(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char pulse[] = "{\"duration\":{\"unit\":\"ns\",\"value\":{\"numerator\":5,\"denominator\":2}}}";
    static const char readout[] = "{\"duration\":{\"unit\":\"ns\",\"value\":{\"numerator\":4,\"denominator\":1}}}";
    static const char unknown[] = "{\"duration\":null}";
    if (!strstr(context, "\"kind\":\"duration\"") && !strstr(context, "\"kind\": \"duration\"")) return 1;
    *reply = !strcmp(name, "lag") ? pulse : !strcmp(name, "read_lat") ? readout : unknown;
    *size = strlen(*reply);
    return 0;
}
'''
        source = HEADER + """defcalgrammar "openpulse";
defcal lag(angle theta) $0 { play(theta); }
defcal read_lat $1 -> bit { return capture(); }
defcal unresolved $0 {}
output duration elapsed; output duration missing;
elapsed = durationof({ lag(pi/4) $0; delay[2ns] $0; bit value = read_lat $1; });
missing = durationof({ unresolved $0; });
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            report = json.loads(cli(source, host, '--run', '--json').stdout)
            self.assertEqual(report['outputs'], {
                'elapsed': {'unit': 'ns', 'value': {'numerator': 9, 'denominator': 2}},
                'missing': None,
            })

    def test_host_models_override_matching_logical_gates_and_keep_other_gates_ideal(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char identity[] = "{\"unitary\":null}";
    if (!strstr(context, "suppress")) return 1;
    *reply = identity;
    *size = strlen(identity);
    return 0;
}
'''
        source = HEADER + """input bool choose;
defcal rx(pi/2) $0 { suppress(); }
if (choose) { x $1; }
bit m = measure $1;
rx(float[64](1+int(m))*pi/4) $0;
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            active = json.loads(cli(source, host, '--input=choose=true', '--run', '--json').stdout)
            fallback = json.loads(cli(source, host, '--input=choose=false', '--run', '--json').stdout)
            self.assertEqual([entry['basis'] for entry in active['statevector']], ['01'])
            self.assertEqual({entry['basis'] for entry in fallback['statevector']}, {'00', '10'})
            opaque = 'OPENQASM 3.0; defcal x $0 { suppress(); } x $0;'
            result = json.loads(cli(opaque, host, '--run', '--json').stdout)
            self.assertEqual(result['statevector'][0]['basis'], '0')

    def test_host_pulse_models_can_supply_reset_and_delay_effects(self):
        if not which('cc'):
            self.skipTest('C compiler required for a test pulse library')
        plugin = r'''
#include "qasmviz_host.h"
#include <string.h>
int qasmviz_pulse_call_v1(const char *name, const char *context, const char **reply, size_t *size) {
    static const char flip[] = "{\"unitary\":[[{\"re\":0,\"im\":0},{\"re\":1,\"im\":0}],"
                                "[{\"re\":1,\"im\":0},{\"re\":0,\"im\":0}]]}";
    if (strcmp(name, "reset") && (strcmp(name, "delay") || !strstr(context, "\"ns\""))) return 1;
    *reply = flip;
    *size = strlen(flip);
    return 0;
}
'''
        source = HEADER + """defcalgrammar "openpulse";
defcal reset $0 { prepare_high(); }
defcal delay(duration wait) $1 { drive_during(wait); }
h $0; reset $0;
delay[5ns] $1;
"""
        with tempfile.TemporaryDirectory() as directory:
            host = host_option(directory, plugin)
            modeled = json.loads(cli(source, host, '--run', '--json').stdout)
            ideal = json.loads(cli(source, '--run', '--json').stdout)
            self.assertEqual([entry['basis'] for entry in modeled['statevector']], ['11'])
            self.assertEqual([entry['basis'] for entry in ideal['statevector']], ['00'])

    def test_builtin_measure_preserves_calibrated_result_types_and_wire_addresses(self):
        calibrations = HEADER + """defcalgrammar "openpulse";
defcal measure $3 -> complex[float[32]] { return capture_v2(drive); }
defcal measure $22 -> bit { return capture_v1(drive); }
"""
        source = calibrations + 'complex[float[32]] signal = measure $3; bit ordinary = measure $1;'
        report = json.loads(cli(source, '--dump', '--cost', '--show', '--json').stdout)
        self.assertEqual(report['qasm3'], source)
        self.assertEqual(report['width'], 4)
        self.assertEqual(report['measurements'], {'lower': 2, 'upper': 2})
        self.assertIsNone(report['t-count']['upper'])
        self.assertIn('measure $3', report['diagram'])
        self.assertIn('requires its pulse backend', cli(source, '--run', check=False).stderr)
        incompatible = calibrations + 'bit value = measure $3;'
        self.assertIn('must match its calibration return type', cli(incompatible, check=False).stderr)
        independent = calibrations + 'bit ordinary = measure $1;'
        simulation = json.loads(cli(independent, '--run', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in simulation['statevector']], ['00'])

    def test_calibration_results_survive_initialization_assignment_and_inlining(self):
        source = HEADER + """defcalgrammar "openpulse";
defcal acquire(angle amplitude) $0 -> bit { return capture_v2(drive, amplitude); }
bit first = acquire(pi/4) $0;
bit second;
acquire(pi/8) $0 -> second;
def sample(angle amplitude) -> bit { return acquire(amplitude) $0; }
second = sample(pi/16);
if (first || second) { t $0; }
"""
        report = json.loads(cli(source, '--dump', '--show', '--cost', '--json').stdout)
        self.assertIn('bit first = acquire', report['qasm3'])
        self.assertIn('second = acquire', report['qasm3'])
        self.assertIn('return capture_v2(drive, amplitude);', report['qasm3'])
        self.assertIn('acquire', report['diagram'])
        self.assertEqual(report['measurements'], {'lower': 3, 'upper': 3})
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': None})
        self.assertNotIn('expected-counts', report)
        for flags in (('--run',), ('--clifford-t', '--dump')):
            self.assertIn('requires its pulse backend', cli(source, *flags, check=False).stderr)
        self.assertIn('cannot represent calibrations', cli(source, '--dump2', check=False).stderr)
        without_result = source.replace('$0 -> bit {', '$0 {', 1)
        self.assertIn('undefined value-returning calibration', cli(without_result, check=False).stderr)

    def test_optional_legacy_register_widths_and_trailing_list_commas(self):
        source = HEADER + """qreg control; qreg data[2]; creg result;
array[uint[8], 2,] seed = {1, 3,};
gate prepare(theta,) q, { rx(theta,) q,; }
def copy(qreg[2] wires, readonly array[uint[8], 2,] values,) -> bit {
    for uint i in {0, 1,} { if (values[i]>0) { prepare(pi,) wires[i],; } }
    return measure wires[1];
}
x control,; cx control, data[1],; result = copy(data, seed,);
"""
        report = json.loads(cli(source, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual(report['clbits'], '00')
        self.assertEqual([entry['basis'] for entry in report['statevector']], ['110'])
        invalid = cli('OPENQASM 2.0; qreg q;', '--dump', check=False)
        self.assertIn('register declaration requires a width', invalid.stderr)

    def test_inverting_gate_definitions_reverses_nested_loop_order(self):
        source = HEADER + """gate layered(passes) w {
    for int i in [1:2:int(passes)] {
        for int j in {0, 1, 2} { h w; p((i+j)*pi/4) w; }
    }
    for int i in [5:-2:0] { p(i*pi/4) w; h w; }
    for int i in [1:-2:6] { x w; }
    for int i in [6:2:1] { y w; }
}
qubit[2] q;
x q[0]; h q[1];
ctrl @ layered(6) q[0], q[1]; inv @ ctrl @ layered(6) q[0], q[1];
h q[1];
"""
        report = json.loads(cli(source, '--run', '--dump', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['10'])
        self.assertAlmostEqual(report['run']['statevector'][0]['re'], 1)
        self.assertNotIn('gate layered', report['qasm3'])
        plain = source.replace('ctrl @ ', '').replace('layered(6) q[0], q[1]', 'layered(6) q[1]')
        targeted = json.loads(cli(plain, '--clifford-t', '--run', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in targeted['statevector']], ['10'])

    def test_discarded_expressions_keep_side_effects_and_short_circuit(self):
        source = HEADER + """def toggle(qubit wire) -> bit { x wire; return measure wire; }
qubit[2] q;
int(toggle(q[0])) + 1;
false && bool(toggle(q[1]));
cos(pi);
(sin(pi/2) + 1.0);
"""
        result = json.loads(cli(source, '--clifford-t', '--dump', '--run', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['10'])
        self.assertIn('cos(pi);', result['qasm3'])
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        host = HEADER + 'extern sample() -> int; 1+sample();'
        self.assertIn('requires a host implementation', cli(host, '--run', check=False).stderr)
        void_call = HEADER + 'extern notify(int); notify(2);'
        self.assertIn('requires a host implementation', cli(void_call, '--run', check=False).stderr)
        self.assertIn('unknown classical function', cli(HEADER + 'undefined();', check=False).stderr)

    def test_subroutines_borrow_register_views_and_return_measurement_registers(self):
        source = HEADER + """const int pairSize = 2;
def readPair(qubit[pairSize] wires) -> bit[2] {
    bit[2] result = measure wires;
    reset wires;
    return result;
}
qubit[5] q; bit[2] first; bit[2] second;
let selected = q[{3, 1}];
x selected[0]; x q[2];
first = readPair(selected);
second = readPair(q[1:2]);
if (first == 1 && second == 2) { x q[4]; }
"""
        result = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertNotIn('def readPair', result['qasm3'])
        self.assertEqual([entry['basis'] for entry in result['run']['statevector']], ['00001'])
        self.assertEqual(json.loads(cli(result['qasm3'], '--run', '--json').stdout), result['run'])
        invalid = source.replace('readPair(q[1:2])', 'readPair(q[1:3])')
        self.assertIn('register argument width', cli(invalid, '--dump', check=False).stderr)

    def test_scalar_subroutine_qubits_capture_runtime_selection_at_call_entry(self):
        source = HEADER + """def flip(qubit address, int ignored) { x address; }
def change(mutable array[int, 1] index) -> int { index[0] = 2; return 0; }
qubit[3] q; array[int, 1] index = {1};
flip(q[index[0]], change(index));
"""
        report = json.loads(cli(source, '--clifford-t', '--run', '--dump', '--json').stdout)
        self.assertEqual([entry['basis'] for entry in report['run']['statevector']], ['010'])
        self.assertEqual(json.loads(cli(report['qasm3'], '--run', '--json').stdout), report['run'])
        duplicate = HEADER + 'def f(qubit a, qubit b) { x a; h b; } qubit[3] q; int n=1; f(q[n],q[n]);'
        self.assertIn('overlapping subroutine arguments', cli(duplicate, '--dump', check=False).stderr)

    def test_geometric_retry_preserves_entangled_spectators_for_later_costs(self):
        source = HEADER + """qubit[3] q;
h q[0]; cx q[0],q[1];
bit success = false;
while (!success) { reset q[0]; h q[0]; success = measure q[0]; }
bit spectator = measure q[1];
if (spectator) { t q[2]; }
"""
        sparse_source = source.replace('qubit[3]', 'qubit[100003]')
        for i in range(3):
            sparse_source = sparse_source.replace(f'q[{i}]', f'q[{100000+i}]')
        for width, circuit in ((3, source), (100003, sparse_source)):
            result = json.loads(cli(circuit, '--json').stdout)
            self.assertEqual(result['width'], width)
            self.assertEqual(result['expected-counts']['resets'], {'numerator': 2, 'denominator': 1})
            self.assertEqual(result['expected-counts']['measurements'], {'numerator': 3, 'denominator': 1})
            self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
            self.assertNotIn('expected-depths', result)

    def test_subroutine_loop_exits_cannot_escape_into_a_callers_loop(self):
        source = HEADER + 'def f() { %s; } qubit q; for int i in [0:1] { f(); x q; }'
        for control in ('break', 'continue'):
            with self.subTest(control=control):
                reply = cli(source % control, '--run', check=False)
                self.assertIn('enclosing loop in the same subroutine', reply.stderr)

    def test_unbounded_classical_execution_stops_with_a_diagnostic(self):
        source = HEADER + 'qubit q; while(true){t q;}'
        out = cli(source, '--run', check=False)
        self.assertEqual(out.returncode, 2)
        self.assertIn('execution budget', out.stderr)

    def test_guard_ready_time_propagates_through_an_integer_assignment(self):
        source = HEADER + """qubit[2] q; bit b; int n; h q[0]; b=measure q[0];
n=int(b)+1; if(n==2){t q[1];}"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 5, 'denominator': 2})

    def test_static_depth_counts_weighted_layers_and_qubit_scoped_barriers(self):
        source = HEADER + 'qubit[3] q; t q[0]; t q[0]; barrier q[0],q[1]; t q[1]; t q[2];'
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['t-depth'], 3)
        self.assertEqual(report['depth'], 3)
        self.assertEqual(report['2q-depth'], 0)

    def test_static_costs_report_virtual_z_and_pulse_weighted_gates(self):
        source = HEADER + 'qubit[2] q; rz(pi/4) q[0]; sx q[0]; cx q[0],q[1]; barrier q[1];'
        report = json.loads(cli(source, '--cx-sx', '--opt=0', '--json').stdout)
        self.assertEqual(report['gates']['display_count'], '2[+1]')
        self.assertEqual(report['gates']['ops'], {'barrier': 1})
        self.assertEqual(report['gates']['virtual'], {'rz': 1})
        self.assertEqual(report['sx-count'], 1)
        self.assertEqual(report['cx-depth'], 1)
        self.assertEqual(report['depth'], 2)
        summary = cli(source, '--cx-sx', '--opt=0', '--cost').stdout
        self.assertIn('gates: 2[+1]  (cx=1, sx=1; barrier=1; rz=1)', summary)
        eagle = json.loads(cli(HEADER + 'qubit[2] q; x q[0]; sx q[1]; x q[1];',
                              '--ibm-eagle', '--opt=0', '--json').stdout)
        self.assertEqual(eagle['sx-count'], 5)
        self.assertEqual(eagle['sx-depth'], 2)

    def test_raw_static_costs_name_the_single_entangler_and_count_mixed_entanglers(self):
        for gate in ('cx', 'cz', 'ecr'):
            with self.subTest(gate=gate):
                source = HEADER + f'qubit[3] q; {gate} q[0],q[1]; barrier q; {gate} q[1],q[2];'
                result = json.loads(cli(source, '--json').stdout)
                self.assertEqual(result[f'{gate}-depth'], 2)
                if gate != 'cx':
                    self.assertEqual(result[f'{gate}-count'], 2)
        source = HEADER + 'qubit[3] q; cx q[0],q[1]; ecr q[1],q[2];'
        result = json.loads(cli(source, '--json').stdout)
        self.assertNotIn('cx-depth', result)
        self.assertNotIn('ecr-depth', result)
        self.assertEqual(result['2q-depth'], 2)

    def test_static_rotation_breakdown_separates_exact_t_and_approximate_costs(self):
        source = HEADER + 'qubit[2] q; rz(pi/4) q[0]; p(0.3) q[1]; cx q[0],q[1]; s q[1];'
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['rotations'], {'count': 3, 'depth': 2,
                         'breakdown': {'0': 1, '1': 1, 'approx': 1}, 't-count': 1, 't-depth': None})
        self.assertIn('rot-count: 2[+1]  (T=1, approx=1; clifford=1)', cli(source, '--cost').stdout)

    def test_clifford_generator_list_can_be_a_separate_argument(self):
        source = HEADER + 'qubit[2] q; cx q[0],q[1];'
        separate = cli(source, '--clifford-t-ext', '[h,s,cz]', '--dump').stdout
        self.assertEqual(separate, cli(source, '--clifford-t-ext=[h,s,cz]', '--dump').stdout)

    def test_retry_has_a_finite_mean_and_preserves_the_success_state(self):
        source = HEADER + """qubit q; bit ready=false; bit seen;
while(!ready){reset q; h q; ready=measure q;}
seen=measure q; if(seen){t q;}"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['measurements']['upper'], None)
        self.assertEqual(report['expected-counts']['measurements'], {'numerator': 3, 'denominator': 1})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 8, 'denominator': 1})

    def test_qasm2_input_and_output_can_combine_with_native_run(self):
        source = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg b[1]; x q[0]; measure q[0] -> b[0]; if(b==1) x q[1];'
        result = json.loads(cli(source, '--clifford-t', '--dump', '--dump2', '--run', '--json').stdout)
        self.assertTrue(result['qasm3'].startswith('OPENQASM 3.0;'))
        self.assertTrue(result['qasm2'].startswith('OPENQASM 2.0;'))
        self.assertIn('if (c == 1)', result['qasm2'])
        self.assertEqual(result['run']['statevector'][0]['basis'], '11')

    def test_qasm2_export_rejects_a_condition_whose_register_changes_in_the_body(self):
        source = HEADER + 'qubit[2] q; bit b; b=measure q[0]; if(b){b=measure q[1];x q[0];}'
        out = cli(source, '--dump2', check=False)
        self.assertEqual(out.returncode, 2)
        self.assertIn('writes the register', out.stderr)
        self.assertEqual(out.stdout, '')

    def test_ripple_adder_expected_counts_do_not_need_a_state_vector(self):
        source = (ROOT / 'tests/circuits/adder-31.qasm').read_text()
        for padding in (0, 100, 100_000):
            with self.subTest(padding=padding):
                circuit = source if not padding else source.replace(
                    'qubit[31] q;', f'qubit[{padding}] unused; qubit[31] q;')
                result = json.loads(cli(circuit, '--json').stdout)
                expected = result['expected-counts']
                self.assertEqual(result['width'], 31 + padding)
                self.assertEqual(expected['t-count'], {'numerator': 36, 'denominator': 1})
                self.assertEqual(expected['2q-count'], {'numerator': 291, 'denominator': 2})
                self.assertEqual(expected['gate-counts']['cp'], {'numerator': 9, 'denominator': 2})
                self.assertEqual(result['expected-depths']['depth'], {'numerator': 279, 'denominator': 2})

    def test_wide_broadcast_keeps_counts_without_materializing_a_schedule(self):
        source = HEADER + 'qubit[10000000] q; h q;'
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['gate-count'], {'lower': 10000000, 'upper': 10000000})
        self.assertIsNone(result['depth'])

    def test_streamed_diagonal_feedback_scales_across_many_reused_bits(self):
        source = HEADER + 'qubit[256] q; bit b; ' + (
            'reset q[255]; h q[255]; b=measure q[255]; if(b){t q[129];}' * 150)
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 75, 'denominator': 1})
        self.assertEqual(report['expected-counts']['measurements'], {'numerator': 150, 'denominator': 1})

    def test_streamed_copies_preserve_the_measurement_version_and_polarity(self):
        source = HEADER + """qubit[20] q; bit raw; bit saved; bool opposite;
h q[0]; raw = measure q[0];
saved = raw;
raw = measure q[2];
opposite = !bool(saved);
if (opposite) { t q[1]; }
if (saved) { t q[1]; }
if (raw == true) { t q[1]; }"""
        report = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})

    def test_mcm_depth_tracks_active_results_across_classical_copies(self):
        source = HEADER + """qubit[70] q; bit raw; bit saved; bit next; bit terminal;
h q[0]; raw = measure q[0]; saved = raw;
raw = measure q[2];
if (saved) { x q[1]; }
next = measure q[1];
if (next) { t q[3]; }
terminal = measure q[3];"""
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['measurements'], {'lower': 4, 'upper': 4})
        self.assertEqual(result['mcm-count'], {'lower': 2, 'upper': 2})
        self.assertEqual(result['mcm-depth'], 2)

    def test_streamed_feedback_corrections_update_later_readouts(self):
        source = HEADER + """qubit[24] q; bit b; bit saved; bit c;
h q[0]; cx q[0],q[1]; b = measure q[0]; saved = b;
b = measure q[3];
if (%s) { x q[1]; }
c = measure q[1]; if (c) { t q[2]; }
h q[8:15];
"""
        for target, (numerator, denominator) in (((), (9, 2)), (('--clifford-t',), (6, 1))):
            for guard, t_cost in (('saved', 0), ('!saved', 1)):
                with self.subTest(target=target, guard=guard):
                    report = json.loads(cli(source % guard, *target, '--cost', '--json').stdout)
                    self.assertEqual(report['expected-counts']['status'], 'exact')
                    self.assertEqual(report['expected-counts']['t-count'], {'numerator': t_cost, 'denominator': 1})
                    self.assertEqual(report['expected-depths']['depth'],
                                     {'numerator': numerator + denominator * t_cost, 'denominator': denominator})

    def test_streamed_feedback_tracks_exact_controlled_phase_effects(self):
        source = HEADER + """qubit[24] q; bit b; bit c;
h q[0]; b = measure q[0]; h q[1]; h q[2];
if (b) { cp(pi) q[1],q[2]; }
c = measure q[1]; if (c) { t q[3]; }
h q[8:15];
"""
        report = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(report['expected-counts']['status'], 'exact')
        for metric in ('t-count', 'cx-count'):
            self.assertEqual(report['expected-counts'][metric], {'numerator': 1, 'denominator': 2})

    def test_terminal_readouts_do_not_require_proving_feedback_effects(self):
        source = HEADER + """qubit[24] q; bit b; bit terminal;
h q[0]; b = measure q[0];
if (b) { h q[1]; }
terminal = measure q[1];
h q[8:15];
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['status'], 'exact')
        self.assertEqual(report['expected-counts']['gate-counts']['h'], {'numerator': 19, 'denominator': 2})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 7, 'denominator': 2})
        observed = json.loads(cli(source + 'if (terminal) { t q[2]; }', '--json').stdout)
        self.assertNotIn('expected-counts', observed)

    def test_streamed_counts_summarize_branch_local_measurements(self):
        source = HEADER + """qubit[24] q; bit outer;
h q[0]; outer = measure q[0];
if (outer) {
    %s
    h q[1]; bit inner = measure q[1];
    if (inner) { t q[2]; }
}
h q[8:15];
"""
        for reset in ('', 'reset q[1];'):
            for flags in ((), ('--clifford-t',)):
                with self.subTest(reset=reset, flags=flags):
                    report = json.loads(cli(source % reset, *flags, '--json').stdout)
                    expected = report['expected-counts']
                    self.assertEqual(expected['status'], 'exact')
                    self.assertEqual(expected['t-count'], {'numerator': 1, 'denominator': 4})
                    self.assertEqual(expected['measurements'], {'numerator': 3, 'denominator': 2})
                    self.assertEqual(report['mcm-count'], {'lower': 1, 'upper': 2})
                    self.assertEqual(report['depth-bounds']['t-depth'], {'lower': 0, 'upper': 1})

        unknown_entry = (source % '').replace('h q[0];', 'h q[1]; h q[0];')
        report = json.loads(cli(unknown_entry, '--json').stdout)
        self.assertEqual(report['expected-counts']['status'], 'partial')
        self.assertIsNone(report['expected-counts']['t-count'])

        corrected = (source % '').replace('if (outer) {', 'if (outer) { x q[1]; }\nif (outer) {', 1)
        corrected = corrected.replace('h q[1]; bit inner', 'bit inner')
        report = json.loads(cli(corrected, '--json').stdout)
        self.assertIsNone(report['expected-counts']['t-count'])

    def test_competing_depth_paths_can_depend_on_four_readouts(self):
        source = HEADER + """qubit[24] q; bit[4] m;
h q[0:3]; m = measure q[0:3];
if (m[0]) { t q[4]; } if (m[1]) { t q[4]; }
if (m[2]) { t q[5]; } if (m[3]) { t q[5]; }
h q[8:15];
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 11, 'denominator': 8})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 27, 'denominator': 8})

    def test_independent_parallel_paths_with_multiple_readouts_per_wire(self):
        for lanes in (3, 40):
            with self.subTest(lanes=lanes):
                source = HEADER + f'qubit[{3 * lanes}] q; bit[{2 * lanes}] m; '
                source += f'h q[0:{2 * lanes - 1}]; m = measure q[0:{2 * lanes - 1}];\n'
                for lane in range(lanes):
                    for key in (2 * lane, 2 * lane + 1):
                        source += f'if (m[{key}]) {{ t q[{2 * lanes + lane}]; }}\n'
                report = json.loads(cli(source, '--json').stdout)
                expected = 2 - Fraction(1, 4)**lanes - Fraction(3, 4)**lanes
                for metric, offset in (('t-depth', 0), ('depth', 2)):
                    value = report['expected-depths'][metric]
                    self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])), expected + offset)

    def test_streamed_depth_uses_readout_versions_and_certified_independence(self):
        header = HEADER + 'qubit[31] q; bit b; '
        repeated = header + (
            'reset q[0]; h q[0]; b=measure q[0]; if(b){t q[1];} ' * 100)
        result = json.loads(cli(repeated, '--json').stdout)
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 50, 'denominator': 1})
        parallel = header + """bit c; h q[0]; h q[1]; b=measure q[0]; c=measure q[1];
if(b){t q[2];} if(c){t q[3];}"""
        result = json.loads(cli(parallel, '--json').stdout)
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 11, 'denominator': 4})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        common = header + """bit c; h q[0]; b=measure q[0]; %s c=measure q[0];
if(b){t q[2];} if(c){t q[3];}"""
        correlated = json.loads(cli(common % '', '--json').stdout)
        self.assertEqual(correlated['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})
        inverted = json.loads(cli(common % 'x q[0];', '--json').stdout)
        self.assertEqual(inverted['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})
        refreshed = json.loads(cli(common % 'reset q[0]; h q[0];', '--json').stdout)
        self.assertEqual(refreshed['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})

    def test_depth_through_chained_conditional_bit_assignments(self):
        source = HEADER + 'qubit[15] q;\n'
        source += ''.join(f'bit m{i};\n' for i in range(7))
        source += ''.join(f'bit v{i};\n' for i in range(6))
        source += ''.join(f'h q[{i}];\n' for i in range(8))
        for i in range(7):
            source += f'cx q[{i}], q[{i+8}]; cx q[{i+1}], q[{i+8}];\n'
        for i in range(7):
            source += f'm{i} = measure q[{i+8}]; reset q[{i+8}];\n'
        for i in range(7):
            guard = 'm0' if i == 0 else f'v{i-1}'
            source += f'if ({guard}) {{ x q[{i+1}]; }}\n'
            if i < 6:
                source += f'if ({guard}) {{ v{i} = m{i+1} ^ true; }} else {{ v{i} = m{i+1}; }}\n'

        for flags in ((), ('--clifford-t-ext',)):
            with self.subTest(flags=flags):
                report = json.loads(cli(source, *flags, '--json').stdout)
                self.assertEqual(report['depth'], 17)
                self.assertEqual(report['t-depth'], 0)
                self.assertEqual(report['expected-counts']['gate-counts']['x'], {'numerator': 7, 'denominator': 2})
                self.assertEqual(report['mcm-count'], {'lower': 7, 'upper': 7})

        lowered = json.loads(cli(source, '--clifford-t', '--json').stdout)
        self.assertEqual(lowered['expected-depths']['depth'], {'numerator': 75, 'denominator': 4})
        self.assertEqual(lowered['t-depth'], 0)

        phases = json.loads(cli(source.replace('{ x q[', '{ t q['), '--json').stdout)
        self.assertEqual(phases['depth'], 17)
        self.assertEqual(phases['expected-depths']['t-depth'], {'numerator': 127, 'denominator': 128})

    def test_parallel_guards_condition_on_one_shared_enable(self):
        n = 80
        source = HEADER + f'qubit[{2*n+1}] q; h q[0:{n}]; bit[{n+1}] m = measure q[0:{n}];\n'
        for i in range(1, n+1):
            source += f'if (m[0] && m[{i}]) {{ t q[{n+i}]; }}\n'
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 20, 'denominator': 1})
        expected = (1 - Fraction(1, 2**n)) / 2
        for metric, offset in (('t-depth', 0), ('depth', 2)):
            value = report['expected-depths'][metric]
            self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])), expected + offset)

    def test_adjacent_readout_guards_keep_only_the_shared_boundary(self):
        n = 96
        source = HEADER + f'qubit[{2*n}] q; h q[0:{n-1}]; bit[{n}] m = measure q[0:{n-1}];\n'
        # Count strings without adjacent ones by their last bit.
        zero, one = 1, 1
        for i in range(n-1):
            source += f'if (m[{i}] && m[{i+1}]) {{ t q[{n+i}]; }}\n'
            zero, one = zero + one, zero
        report = json.loads(cli(source, '--json').stdout)
        value = report['expected-depths']['t-depth']
        self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])),
                         1 - Fraction(zero + one, 2**n))

    def test_weighted_paths_with_shared_and_private_readouts(self):
        source = HEADER + 'qubit[32] q; h q[0:15]; bit[16] m = measure q[0:15];\n'
        for i in range(1, 16):
            source += f'if (m[0]) {{ t q[{16+i}]; }}\n'
            source += f'if (m[{i}]) {{ t q[{16+i}]; t q[{16+i}]; }}\n'
        report = json.loads(cli(source, '--json').stdout)
        value = report['expected-depths']['t-depth']
        self.assertEqual(Fraction(value['numerator'], value['denominator']),
                         Fraction(1, 2) + 2 * (1 - Fraction(1, 2**15)))

    def test_joint_guard_and_competing_depth_use_affine_support(self):
        source = HEADER + """qubit[14] q; h q[0:1]; h q[5:13];
cx q[0], q[2]; cx q[1], q[2]; %s
bit a = measure q[0]; bit b = measure q[1]; bit c = measure q[2];
"""
        for flip, hits, depth in (('', 0, 4), ('x q[2];', 1, 5)):
            with self.subTest(flip=flip):
                joint = source % flip + 'if (a && b && c) { t q[3]; }'
                report = json.loads(cli(joint, '--json').stdout)
                self.assertEqual(report['expected-counts']['t-count'],
                                 {'numerator': hits, 'denominator': 4 if hits else 1})
                lanes = source % flip + 'if (a) { t q[3]; } if (b) { t q[3]; } if (c) { t q[4]; }'
                report = json.loads(cli(lanes, '--json').stdout)
                value = report['expected-depths']['t-depth']
                self.assertEqual(Fraction(value['numerator'], value['denominator']), Fraction(depth, 4))

    def test_redundant_and_inconsistent_parity_constraints_on_parallel_paths(self):
        n = 48
        source = HEADER + f'qubit[{2*n}] q; h q[0:{n-1}]; bit[{n}] m = measure q[0:{n-1}];\n'
        for i in range(n):
            source += f'if (m[{i}] ^ m[{(i+1)%n}]) {{ t q[{n+i}]; }}\n'
        for circuit, probability in ((source, 1 - Fraction(1, 2**(n-1))),
                                     (source.replace('m[0] ^ m[1]', 'm[0] == m[1]'), 1)):
            report = json.loads(cli(circuit, '--json').stdout)
            self.assertEqual(report['expected-counts']['t-count'], {'numerator': n//2, 'denominator': 1})
            for metric, offset in (('t-depth', 0), ('depth', 2)):
                value = report['expected-depths'][metric]
                self.assertEqual(Fraction(int(value['numerator']), int(value['denominator'])), probability + offset)

    def test_parity_controlled_flip_can_feed_a_later_measurement(self):
        source = HEADER + """qubit[14] q; h q[0:1]; h q[5:13];
bit a = measure q[0]; bit b = measure q[1];
if (a == b) { x q[2]; }
bit c = measure q[2];
if (a && b && c) { t q[3]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 4})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 4})

    def test_wide_parity_assignments_snapshot_their_inputs(self):
        parity = ' ^ '.join(f'm[{i}]' for i in range(12))
        source = HEADER + f"""qubit[16] q; h q[0:11]; bit[12] m = measure q[0:11];
bit v = {parity};
if ({parity}) {{ t q[12]; }}
v ^= m[0]; v ^= m[0] ^ true;
if (v) {{ t q[13]; }}
v = v ^ v;
if (v) {{ t q[14]; }}
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['mcm-count'], {'lower': 12, 'upper': 12})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 3, 'denominator': 1})

    def test_conditional_bit_values_can_alias_correlated_readouts(self):
        source = HEADER + """qubit[14] q; bit a; bit b; bit parity; bit v;
h q[0]; h q[1]; h q[5:13]; cx q[0], q[2]; cx q[1], q[2];
a = measure q[0]; b = measure q[1]; parity = measure q[2];
if (!bool(a)) { v = b; } else { v = b ^ true; }
if (v) { t q[3]; } if (parity) { t q[4]; }
"""
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})
        complemented = source.replace('{ v = b; } else { v = b ^ true; }',
                                      '{ v = b ^ true; } else { v = b; }')
        result = json.loads(cli(complemented, '--json').stdout)
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})

    def test_exact_depth_waits_for_conditional_bit_guard(self):
        source = HEADER + """qubit[5] q; bit a; bit b; bit v; bit u;
h q[0]; s q[0]; s q[0]; s q[0]; s q[0]; a = measure q[0];
h q[1]; b = measure q[1];
if (a) { v = b ^ true; } else { v = b; }
if (v) { x q[2]; }
h q[3]; t q[3]; h q[3]; u = measure q[3]; if (u) { t q[4]; }
"""
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['expected-counts']['status'], 'partial')
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 13, 'denominator': 2})

    def test_competing_paths_can_share_a_single_measurement_version(self):
        source = HEADER + """qubit[31] q; bit b; bool opposite;
h q[0]; b = measure q[0]; opposite = !bool(b);
if (b) { t q[1]; t q[1]; }
if (opposite) { t q[2]; }
"""
        report = json.loads(cli(source, '--json').stdout)
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 2})
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 7, 'denominator': 2})

    def test_parallel_expected_depth_groups_paths_by_certified_readout(self):
        source = HEADER + """qubit[31] q; bit[4] m;
h q[0:3]; m = measure q[0:3];
if (m[0]) { t q[4]; } else { t q[8]; }
if (m[1]) { t q[5]; t q[5]; }
if (m[2]) { t q[6]; t q[6]; }
if (m[3]) { t q[7]; t q[7]; }
"""
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 4, 'denominator': 1})
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 15, 'denominator': 8})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 31, 'denominator': 8})
        correlated = source.replace('h q[0:3];', 'h q[0:2]; cx q[2], q[3];')
        result = json.loads(cli(correlated, '--json').stdout)
        self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 7, 'denominator': 4})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 17, 'denominator': 4})

    def test_streamed_expectations_follow_single_readout_through_integer_arithmetic(self):
        source = HEADER + """qubit[31] q; bit b;
h q[0]; b = measure q[0];
int[64] n = int(b) + 2; n += 4;
int[64] saved = n; n = n + 10;
if (saved + saved > 12) { t q[1]; }
if (n == 16) { s q[2]; }
"""
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(result['expected-counts']['gate-counts']['s'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 3, 'denominator': 1})
        two_sources = source.replace('int[64] n = int(b) + 2;',
                                     'h q[3]; bit c=measure q[3]; int[64] n = int(b) + int(c) + 2;')
        exact = json.loads(cli(two_sources, '--json').stdout)
        self.assertEqual(exact['expected-counts']['t-count'], {'numerator': 3, 'denominator': 4})
        # Reuse the destination bits after saving the computed integer.
        # The guard still depends on the original readout versions.
        large_footprint = two_sources.replace('h q[3];', 'h q[3]; h q[8:15];').replace(
            'if (saved', 'b = measure q[4]; c = measure q[5];\nif (saved')
        report = json.loads(cli(large_footprint, '--json').stdout)
        self.assertEqual(report['expected-counts']['status'], 'exact')
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(report['expected-counts']['gate-counts']['s'], {'numerator': 1, 'denominator': 4})
        self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})
        self.assertEqual(report['mcm-count'], {'lower': 2, 'upper': 2})

    def test_many_independent_feedback_paths_keep_the_full_exact_fraction(self):
        source = HEADER + 'qubit[160] q; bit[80] m; h q[0:79]; m = measure q[0:79];\n'
        for i in range(80):
            operations = f't q[{80+i}];' * (1 if i < 40 else 2)
            source += f'if (m[{i}]) {{ {operations} }}\n'
        denominator = 1 << 80
        deficit = (1 << 40) + 1
        result = json.loads(cli(source, '--json').stdout)
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 60, 'denominator': 1})
        self.assertEqual(result['expected-depths']['t-depth'],
                         {'numerator': str(2*denominator-deficit), 'denominator': str(denominator)})
        text = cli(source, '--cost').stdout
        self.assertIn(f'E[depth]: 3 + {denominator-deficit}/{denominator}', text)

    def test_draw_and_fold_show_the_selected_circuit(self):
        source = HEADER + 'qubit[2] q; bit m; x q[0]; m=measure q[0]; if(m){cx q[0],q[1]; x q[1];}'
        output = cli(source).stdout
        self.assertIn('If-0', output)
        self.assertIn('┤M├', output)
        self.assertIn('depth:', output)
        compact = cli(source, '--compact', '--show', '--no-cost').stdout
        self.assertIn('M→m', compact)
        self.assertEqual(len(compact.splitlines()), 2)
        result = json.loads(cli(source, '--clifford-t', '--show', '--fold=24',
                                '--dump', '--dump2', '--run', '--cost', '--json').stdout)
        self.assertGreater(result['diagram'].count('q_0:'), 1)
        self.assertIn('OPENQASM 3.0', result['qasm3'])
        self.assertIn('OPENQASM 2.0', result['qasm2'])
        self.assertEqual(result['run']['clbits'], '1')
        self.assertEqual(result['width'], 2)

    def test_show_without_cost_can_be_selected_separately(self):
        source = HEADER + 'qubit q; h q;'
        self.assertEqual(set(json.loads(cli(source, '--show', '--json').stdout)), {'diagram'})
        self.assertNotIn('gate-count:', cli(source, '--show', '--no-cost').stdout)

    def test_unsupported_synthesis_and_malformed_inputs_have_locations(self):
        for body, message in [
            ('qubit q; complex a; rz(a) q;', 'finite classical domain'),
            ('qubit[2] q; cx q[0],q[0];', 'overlapping'),
            ('qubit[2] q; cx q,q[1];', 'overlapping'),
            ('qubit[2] q; x q[2];', 'out of range'),
            ('qubit[2] q; bit b; cx q[int(b)],q[0];', 'overlapping'),
            ('qubit q; if (b) h q;', 'undeclared'),
            ('qubit q; bit[2] b; b=measure q;', 'same width'),
            ('qubit q; if (true) { h q;', "expected '}'"),
        ]:
            with self.subTest(body=body):
                reply = cli(HEADER + body, '--clifford-t', '--dump', check=False)
                self.assertEqual(reply.returncode, 2)
                self.assertRegex(reply.stderr, r'^stdin:\d+:\d+:')
                self.assertIn(message, reply.stderr)
                self.assertEqual(reply.stdout, '')


if __name__ == '__main__':
    unittest.main()
