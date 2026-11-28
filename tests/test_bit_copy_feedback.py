from fractions import Fraction
import unittest

import openqasm3
from qiskit import QuantumCircuit
from qiskit.circuit.classical import expr, types

from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_expected import Budget, Limits
from qasmviz_expected_qasm import Executor as SourceExecutor
from test_expected_costs import circuit_costs, expected


def source(body):
    return openqasm3.parse('include "stdgates.inc"; ' + body)


class BitCopyFeedbackTests(unittest.TestCase):
    def test_copies_snapshot_the_old_measurement_and_its_polarity(self):
        program = source("""qubit[3] q; bit m; h q[0]; m=measure q[0]; bit saved=!m;
m=measure q[1]; if(saved){t q[2];} if(m){t q[2];} if(!saved){t q[2];}""")
        circ = QuantumCircuit(3, 1)
        m = circ.clbits[0]
        saved = expr.Var.new('saved', types.Bool())
        circ.add_uninitialized_var(saved)
        circ.h(0)
        circ.measure(0, m)
        circ.store(saved, expr.logic_not(m))
        circ.measure(1, m)
        for guard in (saved, (m, True), expr.logic_not(saved)):
            with circ.if_test(guard):
                circ.t(2)
        for report in (collect_dynamic_costs(program), circuit_costs(circ)):
            self.assertEqual(expected(report, 't-count'), 1)
            self.assertEqual(report['expected-depths']['depth'], {'numerator': 7, 'denominator': 2})

    def test_bit_copy_waits_for_an_earlier_destination_and_forces_a_later_write_to_wait(self):
        program = source("""qubit[4] q; bit m; bit saved; h q[0]; m=measure q[0];
x q[1]; x q[1]; x q[1]; x q[1]; x q[1]; saved=measure q[1];
saved=m; m=measure q[2]; x q[2]; x q[2]; if(saved){t q[3];}""")
        result = collect_dynamic_costs(program)
        self.assertEqual(expected(result, 't-count'), Fraction(1, 2))
        self.assertEqual(result['depth'], 9)

    def test_many_copied_guards_need_one_execution_path(self):
        rounds = 96
        program = source('qubit[2] q; bit[2] b; ' +
                         'reset q[0]; h q[0]; b[0]=measure q[0]; b[1]=!b[0]; if(b[1]){t q[1];}' * rounds)
        budget = Budget(Limits(paths=1))
        path, = SourceExecutor(program, budget).run()
        self.assertEqual(path.counts['t-count'], Fraction(rounds, 2))
        self.assertEqual(budget.paths, 1)

    def test_copying_an_uninitialized_bit_does_not_create_a_measurement(self):
        program = source('qubit q; bit m; bit saved=m; if(saved){t q;}')
        self.assertIsNone(expected(collect_dynamic_costs(program), 't-count'))

    def test_dead_control_flow_and_boolean_identity_guards_keep_one_path(self):
        from qasmviz import _dynamic_t_cost
        from qasmviz_expected_circuit import Executor as CircuitExecutor
        rounds = 80
        program = source('qubit[2] q; bit m; if(false){while(m){t q[0];}} '
                         'while(false){while(m){t q[0];}} ' +
                         'reset q[0]; h q[0]; m=measure q[0]; if(bool(m) && true){t q[1];}' * rounds)
        circuit = QuantumCircuit(2, 1)
        m = circuit.clbits[0]
        with circuit.if_test(expr.lift(False)):
            with circuit.while_loop((m, True)):
                circuit.t(0)
        with circuit.while_loop(expr.lift(False)):
            with circuit.while_loop((m, True)):
                circuit.t(0)
        for _ in range(rounds):
            circuit.reset(0)
            circuit.h(0)
            circuit.measure(0, m)
            with circuit.if_test(expr.logic_or(False, m)):
                circuit.t(1)
        for executor in (SourceExecutor(program, Budget(Limits(paths=1))),
                         CircuitExecutor(circuit, _dynamic_t_cost, Budget(Limits(paths=1)))):
            path, = executor.run()
            self.assertEqual(path.counts['t-count'], rounds // 2)
            self.assertEqual(executor.budget.paths, 1)
