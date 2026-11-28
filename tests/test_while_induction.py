from fractions import Fraction
import unittest
from unittest.mock import patch

import openqasm3

from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_expected import Budget, NotEasy
from qasmviz_expected_qasm import Executor
from test_expected_costs import HEADER, expected


def program(statements):
    return openqasm3.parse(HEADER + 'qubit q; ' + statements)


class WhileInductionTests(unittest.TestCase):
    def test_counted_while_preserves_the_guard_and_final_counter(self):
        source = program('''bit b; h q; b=measure q; int i=1;
while(i<=5){if(b){t q;} i+=2;} if(i==7){x q;}''')
        result = collect_dynamic_costs(source)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 3})
        self.assertEqual(expected(result, 't-count'), Fraction(3, 2))
        self.assertEqual(expected(result, 'gate-counts', 'x'), 1)

    def test_count_down_to_a_measurement_dependent_bound(self):
        source = program('''bit b; h q; b=measure q; int limit=int(b); int i=4;
while(i>limit){t q; i-=1;} if(i==0){x q;}''')
        result = collect_dynamic_costs(source)
        self.assertEqual(expected(result, 't-count'), Fraction(7, 2))
        self.assertEqual(expected(result, 'gate-counts', 'x'), Fraction(1, 2))

    def test_large_fixed_trip_counts_are_costed_without_executing_the_body(self):
        source = program('int i=0; while(i<1000000000000){t q; i+=2;}')
        result = collect_dynamic_costs(source)
        self.assertEqual(result['t-count'], {'lower': 500000000000, 'upper': 500000000000})
        expensive = program('int i=0; bit b; while(i<1000000000000){h q; b=measure q; i+=1;}')
        with patch('qasmviz_expected_qasm.measure', side_effect=AssertionError('measured inside a large loop')):
            with self.assertRaisesRegex(NotEasy, 'iteration limit'):
                Executor(expensive, Budget()).run()

    def test_counter_overflow_and_mutable_or_skipped_updates_stay_unknown(self):
        for head, condition, body in (
                ('uint[2] i=2;', 'i<=3', 'i+=1;'),
                ('int n=4; int i=0;', 'i<n', 'n+=1; i+=1;'),
                ('int i=0;', 'i<4', 'i=0; i+=1;'),
                ('int i=0;', 'i<4', 'continue; i+=1;'),
                ('int i=4;', 'i>0', 'i+=1;')):
            with self.subTest(condition=condition, body=body):
                result = collect_dynamic_costs(program(head + ' while(' + condition + '){t q;' + body + '}'))
                self.assertIsNone(result['t-count']['upper'])
                self.assertIsNone(expected(result, 't-count'))

    def test_literal_false_loop_skips_an_unreachable_unsupported_loop(self):
        source = program('bit b; while(false){while(b){t q;}} h q; b=measure q; if(b){t q;}')
        self.assertEqual(expected(collect_dynamic_costs(source), 't-count'), Fraction(1, 2))
