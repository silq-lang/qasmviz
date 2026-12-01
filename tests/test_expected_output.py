from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest

from qasmviz_dynamic_costs import print_dynamic_costs


ROOT = Path(__file__).resolve().parents[1]


def render(costs):
    output = StringIO()
    with redirect_stdout(output):
        print_dynamic_costs(costs)
    return output.getvalue()


def cli(*args, source):
    return subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), *args],
                          input=source, text=True, capture_output=True, timeout=60)


class ExpectedOutputTests(unittest.TestCase):
    def test_mixed_numbers_preserve_integer_precision(self):
        for numerator, denominator, text in (
            (291, 2, '145 + 1/2'),
            (3, 4, '0 + 3/4'),
            (4, 3, '1 + 1/3'),
            (3, 1, '3'),
            (0, 1, '0'),
            (3 * 10**40 + 1, 3, f'{10**40} + 1/3'),
        ):
            with self.subTest(numerator=numerator, denominator=denominator):
                costs = {
                    'width': 1, 't-count': {'lower': 0, 'upper': None},
                    'expected-counts': {'t-count': {'numerator': numerator, 'denominator': denominator}},
                }
                self.assertIn(f'E[t-count]: {text}  [≥ 0]\n', render(costs))

    def test_each_metric_is_one_line_with_its_bounds_inline(self):
        costs = {
            'width': 1,
            'gate-count': {'lower': 1, 'upper': 2},
            'gate-counts': {'h': {'lower': 1, 'upper': 1}, 't': {'lower': 0, 'upper': 1}},
            't-count': {'lower': 0, 'upper': None},
            'measurements': {'lower': 1, 'upper': 1},
            'resets': {'lower': 0, 'upper': 0},
            'depth-bounds': {'depth': {'lower': 2, 'upper': 3}},
            'expected-depths': {'depth': {'numerator': 5, 'denominator': 2}},
            'expected-counts': {
                'gate-count': {'numerator': 3, 'denominator': 2},
                'gate-counts': {'h': {'numerator': 1, 'denominator': 1}, 't': {'numerator': 1, 'denominator': 2}},
                't-count': None,
                'measurements': {'numerator': 1, 'denominator': 1},
                'resets': {'numerator': 0, 'denominator': 1},
                'status': 'partial', 'initial-state': 'zero',
                'reason': 'some gate costs are unknown',
            },
        }
        before = deepcopy(costs)
        self.assertEqual(render(costs),
                         '       width: 1\n'
                         '    E[gates]: 1 + 1/2  [1..2]  (h=1, t=0 + 1/2 [0..1])\n'
                         '    E[depth]: 2 + 1/2  [2..3]\n'
                         '     t-count: ≥ 0\n'
                         '     t-depth: unknown\n'
                         'measurements: 1\n'
                         'expectation unavailable: some gate costs are unknown.\n')
        self.assertEqual(costs, before)  # Rendering leaves the structured report intact.

    def test_exact_values_are_not_shown_as_expectations(self):
        for expected in (
            None,
            {'gate-count': {'numerator': 2, 'denominator': 1}, 't-count': None,
             'reason': 'measurement expression limit reached'},
            {'gate-count': {'numerator': 2, 'denominator': 1}},
        ):
            costs = {
                'width': 1,
                'gate-count': {'lower': 2, 'upper': 2},
                't-count': {'lower': 0, 'upper': 3},
            }
            if expected is not None:
                costs['expected-counts'] = expected
            with self.subTest(expected=expected):
                output = render(costs)
                self.assertNotIn('E[', output)
                self.assertIn('  gates: 2\n', output)
                self.assertIn('t-count: 0..3\n', output)
                self.assertEqual('expectation unavailable' in output, bool(expected and 'reason' in expected))

    def test_zero_expectation_refines_a_nontrivial_bound(self):
        costs = {'width': 1, 't-count': {'lower': 0, 'upper': 1},
                 'expected-counts': {'t-count': {'numerator': 0, 'denominator': 1}}}
        self.assertIn('E[t-count]: 0  [0..1]\n', render(costs))

    def test_zero_metrics_are_omitted_and_labels_are_aligned(self):
        costs = {'width': 12, 'gate-count': {'lower': 3, 'upper': 3}, 'depth': 2,
                 't-count': {'lower': 0, 'upper': 0}, '2q-count': {'lower': 0, 'upper': 0},
                 'measurements': {'lower': 0, 'upper': 0}, 'resets': {'lower': 0, 'upper': 0},
                 'gate-counts': {'tdg': {'lower': 1, 'upper': 1}, 'cx': {'lower': 1, 'upper': 1},
                                 'h': {'lower': 1, 'upper': 1}}}
        self.assertEqual(render(costs), 'width: 12\ngates: 3  (cx=1, h=1, tdg=1)\ndepth: 2\n')

    def test_cli_text_is_concise_and_json_keeps_numeric_fractions(self):
        source = 'include "stdgates.inc"; qubit q; bit b; h q; b=measure q; if(b) { t q; }'
        for mode in ([], ['--clifford-t']):
            for output in ('--cost', '--json'):
                with self.subTest(mode=mode, output=output):
                    result = cli(*mode, output, source=source)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if output == '--json':
                        expected = json.loads(result.stdout)['expected-counts']
                        self.assertEqual(expected['t-count'], {'numerator': 1, 'denominator': 2})
                        self.assertEqual(expected['measurements'], {'numerator': 1, 'denominator': 1})
                        self.assertEqual(expected['initial-state'], 'zero')
                    else:
                        lines = [line for line in result.stdout.splitlines() if 'clbits' not in line]
                        self.assertEqual(lines, [
                            '       width: 1',
                            '    E[gates]: 1 + 1/2  [1..2]  (h=1, t=0 + 1/2 [0..1])',
                            '    E[depth]: 2 + 1/2  [2..3]',
                            '  E[t-count]: 0 + 1/2  [0..1]',
                            '  E[t-depth]: 0 + 1/2  [0..1]',
                            'measurements: 1',
                        ])

    def test_variable_named_gates_are_marked_when_the_total_is_fixed(self):
        source = ('include "stdgates.inc"; qubit q; bit b; h q; b=measure q; '
                  'if(b){x q;} else {z q;}')
        result = cli('--cost', source=source)
        self.assertIn('gates: 2  (h=1, E[x]=0 + 1/2 [0..1], E[z]=0 + 1/2 [0..1])\n', result.stdout)
        self.assertIn(' depth: 3\n', result.stdout)

    def test_cli_fixed_costs_have_no_expectations(self):
        source = ('include "stdgates.inc"; qubit q; bit b; h q; b=measure q; '
                  'if(b) { x q; } else { x q; }')
        for mode, gates in (([], '2  (h=1, x=1)'), (['--clifford-t'], '5  (h=3, s=2)')):
            result = cli(*mode, '--cost', source=source)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'gates: {gates}\n', result.stdout)
            self.assertNotIn('E[', result.stdout)
            self.assertNotIn('..', result.stdout)

    def test_static_and_dynamic_reports_share_one_layout(self):
        static = cli('--clifford-t', '--cost', source='include "stdgates.inc"; qubit[2] q; h q[0]; t q[0]; cx q[0],q[1];')
        self.assertEqual(static.stdout,
                         '   width: 2\n'
                         '   gates: 3  (cx=1, h=1, t=1)\n'
                         '   depth: 3\n'
                         'cx-count: 1\n'
                         'cx-depth: 1\n'
                         ' t-count: 1\n'
                         ' t-depth: 1\n')


if __name__ == '__main__':
    unittest.main()
