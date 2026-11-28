from fractions import Fraction
import unittest

import openqasm3

from qasmviz_constants import ConstantEvaluationError, ConstantEvaluator
from qasmviz_qasm3 import compile_clifford_t_source_with_ast
from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_source_costs import original_costs
from test_expected_costs import HEADER, expected


class BitFunctionTests(unittest.TestCase):
    def test_rotating_a_measured_word_and_counting_its_ones(self):
        source = HEADER + """qubit[2] q; bit[2] word; int n=0; h q[0]; word=measure q;
word=rotl(word,-1); if(popcount(word)==1 && word[1]){t q[1];}"""
        for report in (original_costs(openqasm3.parse(source)),
                       collect_dynamic_costs(compile_clifford_t_source_with_ast(source)[1])):
            self.assertEqual(expected(report, 't-count'), Fraction(1, 2))

    def test_signed_rotation_distances_reduce_modulo_the_declared_width(self):
        for call, want in (('rotl("10001",-1)', 24), ('rotr("10001",-1)', 3),
                           ('rotr("10001",10000000000000000000001)', 24),
                           ('rotl("10001",0)', 17), ('popcount("0000111")', 3)):
            expr = openqasm3.parse('int k=' + call + ';').statements[0].init_expression
            self.assertEqual(ConstantEvaluator({}).evaluate(expr).value, want)
        for call in ('popcount(42)', 'rotl("1")', 'rotr("11",true)'):
            expr = openqasm3.parse('int k=' + call + ';').statements[0].init_expression
            with self.assertRaises(ConstantEvaluationError):
                ConstantEvaluator({}).evaluate(expr)

    def test_population_count_can_address_a_qubit_at_runtime(self):
        source = HEADER + """qubit[3] q; bit[2] b; bit m; h q[0]; b=measure q[0:1];
x q[popcount(b)]; m=measure q[1]; if(m){t q[2];}"""
        _, compiled = compile_clifford_t_source_with_ast(source, optimization_level=0)
        self.assertEqual(expected(collect_dynamic_costs(compiled), 't-count'), Fraction(1, 2))

    def test_shadowed_function_is_never_folded_as_a_builtin(self):
        program = openqasm3.parse(HEADER + 'qubit q; int popcount; if(popcount("11")==2){t q;}')
        self.assertIsNone(original_costs(program))
