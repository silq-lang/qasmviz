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
                self.assertIn('E[gates]: 2 + 1/2  [1..4]  (h=2 + 1/4 [1..3], x=0 + 1/4 [0..1])', result.stdout)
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
        for body in ('unknown q[0];', 'rz(1,2) q[0];', 'gate f a { t a; } f q[0];',
                     'cx q[0],q[0];', 'cx q[0];', 'x missing;', 'x q[2];',
                     'bit b; b=measure q;', 'missing=measure q[0];', 'ctrl(2) @ y q[0],q[1];', 'include "other.inc";'):
            with self.subTest(body=body):
                program = openqasm3.parse(HEADER + 'qubit[2] q; int n; ' + body)
                self.assertIsNone(original_costs(program))

    def test_multiple_files_preserve_input_order(self):
        a = ROOT / 'tests/conformance/bell.qasm'
        b = ROOT / 'tests/conformance/classical-dataflow.qasm'
        result = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), '--json', str(a), str(b)],
                                capture_output=True, text=True, check=True)
        self.assertEqual([row['file'] for row in json.loads(result.stdout)], [str(a), str(b)])


    def test_raw_rotations_keep_source_counts_and_canonical_feedback(self):
        source = HEADER + """qubit[2] q; int n=1; bit b; rx(pi/2) q[0]; b=measure q[0];
if(b && n==1){p(pi/4) q[1]; cp(pi) q[0],q[1];}"""
        report = original_costs(openqasm3.parse(source))
        self.assertEqual(report['t-count'], {'lower': 0, 'upper': 1})
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(report['expected-counts']['gate-count'], {'numerator': 2, 'denominator': 1})
        self.assertEqual(set(report['gate-counts']), {'rx', 'p', 'cp'})

    def test_arbitrary_phase_leaves_only_its_synthesis_cost_unknown(self):
        source = HEADER + 'qubit q; int i=2; if(i==2){rz(pi/7) q;}'
        report = original_costs(openqasm3.parse(source))
        self.assertIsNone(report['t-count']['upper'])
        self.assertIsNone(report['expected-counts']['t-count'])
        self.assertEqual(report['expected-counts']['gate-count'], {'numerator': 1, 'denominator': 1})

    def test_toffoli_measurement_uses_its_logical_operation(self):
        source = HEADER + """qubit[3] q; int n=0; bit b; h q[0]; h q[1];
ccx q[0],q[1],q[2]; b=measure q[2]; if(b){t q[2];}"""
        report = original_costs(openqasm3.parse(source))
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 29, 'denominator': 4})
        self.assertEqual(report['expected-counts']['gate-counts']['t'], {'numerator': 1, 'denominator': 4})

    def test_only_unshadowed_constants_fix_source_rotation_angles(self):
        prefix = HEADER + 'const float theta=pi/4; qubit q; int n=1; '
        report = original_costs(openqasm3.parse(prefix + 'if(n==1){p(theta) q;}'))
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        shadowed = original_costs(openqasm3.parse(prefix + 'if(n==1){int theta=2; p(theta) q;}'))
        self.assertIsNone(shadowed['expected-counts']['t-count'])

    def test_controlled_source_gates_agree_with_imported_feedback(self):
        from qiskit_qasm3_import import parse
        from qasmviz_phases import normalize_controlled_phases
        from test_expected_costs import circuit_costs

        body = """qubit[3] q; bit b; h q[0]; negctrl @ gphase(-pi/4) q[0]; t q[0];
h q[0]; b=measure q[0]; if(b){negctrl @ x q[1],q[2];} ctrl @ x q[1],q[2];
gphase(pi/7); b=measure q[2]; if(b){t q[2];}"""
        raw = original_costs(openqasm3.parse(HEADER + 'int n; ' + body))
        imported = circuit_costs(normalize_controlled_phases(parse(HEADER + body)))
        for metric in ('gate-count', 'gate-counts', 't-count', '2q-count', 'cx-count', 'measurements'):
            self.assertEqual(raw[metric], imported[metric])
            self.assertEqual(raw['expected-counts'][metric], imported['expected-counts'][metric])
        self.assertEqual(raw['expected-counts']['gate-counts']['cx_o0'], {'numerator': 1, 'denominator': 2})
        self.assertEqual(raw['expected-counts']['t-count'], {'numerator': 5, 'denominator': 2})

    def test_open_control_applies_to_zero_and_preserves_synthesis_uncertainty(self):
        source = HEADER + """int n; qubit[2] q; bit b; negctrl(1) @ y q[0],q[1];
negctrl @ p(pi/7) q[0],q[1]; b=measure q[1]; if(b){t q[0];}"""
        result = original_costs(openqasm3.parse(source))
        self.assertEqual(result['expected-counts']['gate-counts']['t'], {'numerator': 1, 'denominator': 1})
        self.assertIsNone(result['expected-counts']['t-count'])
        self.assertEqual(set(result['gate-counts']), {'cy_o0', 'cp_o0', 't'})

    def test_logical_t_depth_includes_controlled_phases_in_the_prefix(self):
        result = original_costs(openqasm3.parse(HEADER + """qubit q;
gphase(pi/3); ctrl @ gphase(pi/4) q; negctrl @ gphase(pi/4) q; int n; if(n==1){h q;}"""))
        self.assertEqual(result['t-depth'], 2)

    def test_lexical_source_constants_and_local_measurement_destinations(self):
        body = """qubit q; const float theta=pi/4; int n=1;
if(n==1){const float theta=pi/2; p(theta) q; bit b=measure q; if(b){x q;}}
p(theta) q;"""
        report = original_costs(openqasm3.parse(HEADER + body))
        self.assertEqual(report['expected-counts']['t-count'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(report['expected-counts']['measurements'], {'numerator': 1, 'denominator': 1})

    def test_source_uses_require_the_correct_binding_at_that_statement(self):
        for body in ('x q; qubit q;', 'qubit q; if(false){int q; x q;}',
                     'qubit q; if(false){int t; t q;}', 'qubit q; if(missing){x q;}',
                     'qubit q; p(theta) q; const float theta=pi/4;',
                     'qubit q; const int k=1; k=2; x q;',
                     'qubit q; const bit b=true; b=measure q;',
                     'qubit q; if(false){bit b;} b=measure q;'):
            with self.subTest(body=body):
                self.assertIsNone(original_costs(openqasm3.parse(HEADER + 'int n; ' + body)))

    def test_cli_costs_correlated_runtime_wire_selections_without_a_target(self):
        source = HEADER + """qubit[3] q; bit b; bit m; int n; x q[0]; h q[2]; b=measure q[2];
cx q[int(b)],q[1-int(b)]; m=measure q[1]; if(m){t q[2];}"""
        run = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), '--json'],
                             input=source, text=True, capture_output=True, check=True)
        result = json.loads(run.stdout)
        self.assertEqual(result['gate-counts']['cx'], {'lower': 1, 'upper': 1})
        self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})

    def test_runtime_wire_validation_checks_each_distinct_scalar_bit(self):
        prefix = HEADER + 'qubit[2] q; int n; bit a; bit b; '
        for gate in ('cx q[int(a)],q[1-int(b)];', 'x q[int(a)+2];', 'x missing[int(b)];'):
            with self.subTest(gate=gate):
                self.assertIsNone(original_costs(openqasm3.parse(prefix + gate)))
        self.assertIsNotNone(original_costs(openqasm3.parse(prefix + 'cx q[int(a)-1],q[int(a)];')))

    def test_io_declarations_allow_costs_independent_of_unbound_inputs(self):
        source = HEADER + """input uint[16] shots; output bit result; qubit q; int n;
h q; result=measure q; if(result){t q;}"""
        for flags in ([], ['--clifford-t']):
            run = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), '--json', *flags],
                                 input=source, text=True, capture_output=True, check=True)
            result = json.loads(run.stdout)
            self.assertEqual(result['expected-counts']['t-count'], {'numerator': 1, 'denominator': 2})
            self.assertEqual(result['expected-depths']['depth'], {'numerator': 5, 'denominator': 2})

    def test_no_probability_is_assigned_to_an_external_input(self):
        source = HEADER + 'input bool enable; output bit out; qubit q; if(enable){t q;} out=measure q;'
        result = original_costs(openqasm3.parse(source))
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 1})
        self.assertIsNone(result['expected-counts']['t-count'])
        self.assertEqual(result['expected-counts']['measurements'], {'numerator': 1, 'denominator': 1})

    def test_parameterized_diagonal_with_output_readout(self):
        source = HEADER + 'input float theta; output bit out; qubit q; int n; x q; rz(theta) q; out=measure q; if(out){t q;}'
        result = original_costs(openqasm3.parse(source))
        self.assertIsNone(result['expected-counts']['t-count'])
        self.assertEqual(result['expected-counts']['gate-counts']['t'], {'numerator': 1, 'denominator': 1})
