from fractions import Fraction
import inspect
import json
from pathlib import Path as FilePath
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import openqasm3
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.classical import expr
from qiskit.circuit.library import XGate, get_standard_gate_name_mapping
from qiskit.quantum_info import DensityMatrix, Operator, Pauli, Statevector

from qasmviz import collect_costs, _dynamic_t_cost
from qasmviz_dynamic_costs import collect_dynamic_costs
from qasmviz_expected import (
    Budget, Event, Limits, NotEasy, ONE, Path, _pull_gate,
    attach_expected_counts, gate, measure, probability_one,
)
from qasmviz_expected_circuit import Executor as CircuitExecutor
from qasmviz_expected_qasm import Executor as SourceExecutor
from qasmviz_qasm3 import compile_clifford_t_source_with_ast


ROOT = FilePath(__file__).resolve().parents[1]
HEADER = 'include "stdgates.inc";\n'


def circuit_costs(circuit):
    options = {name: False for name in inspect.signature(collect_costs).parameters if name != 'circuit'}
    return collect_costs(circuit, **options)


def source_costs(source, **options):
    _, program = compile_clifford_t_source_with_ast(HEADER + source, optimization_level=0, **options)
    return collect_dynamic_costs(program)


def expected(result, metric, name=None):
    value = result['expected-counts'][metric]
    if name is not None:
        value = value[name]
    return None if value is None else Fraction(value['numerator'], value['denominator'])


def pauli(x, z, n):
    return Pauli(([(z >> i) & 1 for i in range(n)], [(x >> i) & 1 for i in range(n)]))


class ExactProbabilityTests(unittest.TestCase):
    def test_sparse_conjugation_matches_every_small_pauli_matrix(self):
        # Independent numerical matrix checks of all exact symbolic rules.
        mapping = get_standard_gate_name_mapping()
        for name in ('h', 'x', 'y', 'z', 's', 'sdg', 'sx', 'sxdg', 'cx', 'cy', 'cz',
                     'swap', 'iswap', 'ecr', 'dcx', 't', 'tdg', 'ccx', 'ccz', 'cs', 'csdg'):
            operation = mapping[name]
            n, matrix = operation.num_qubits, Operator(operation).data
            for x in range(1 << n):
                for z in range(1 << n):
                    with self.subTest(gate=name, x=x, z=z):
                        terms = _pull_gate({(x, z): ONE}, name, tuple(range(n)), Budget())
                        actual = np.zeros_like(matrix)
                        for (a, b), (r, s) in terms.items():
                            actual += (float(r) + np.sqrt(2) * float(s)) * pauli(a, b, n).to_matrix()
                        np.testing.assert_allclose(actual, matrix.conj().T @ pauli(x, z, n).to_matrix() @ matrix,
                                                   atol=2e-14, rtol=0)

    def test_unconditional_feedback_only_pulls_observables_on_its_wires(self):
        from qasmviz_expected import _pull_event
        # The feedback may be arbitrarily long. An observable on qubit 2
        # survives even if it is entangled with the instrument's inputs.
        arm = (Event('gate', (1,), ('h',)),) * 2000
        channel = Event('instrument', (0, 1), ((), ((), arm)))
        spectator = {(0, 4): ONE}
        self.assertEqual(_pull_event(spectator, channel, Budget(Limits(steps=3))), spectator)

        # Some terms can overlap the channel even when others do not.
        short = Event('instrument', (0, 1), ((), ((), arm[:1])))
        local = {(0, 2): ONE}
        result = _pull_event(local | spectator, short, Budget())
        self.assertEqual(result, _pull_event(local, short, Budget()) | spectator)

    def test_symbolic_fallback_checks_its_budget_before_copying_history(self):
        from qasmviz_expected import WorkLimit, _zero_expectation

        class LongHistory:
            def __len__(self):
                return 1000

            def __reversed__(self):
                raise AssertionError('traversed a history beyond the remaining work budget')

        with self.assertRaises(WorkLimit):
            _zero_expectation(LongHistory(), 0, Budget(Limits(steps=4)))

    def test_measurement_conditioning_and_reset_match_density_matrices(self):
        circuit = QuantumCircuit(3)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.cx(1, 2)
        history = tuple(Event('gate', tuple(circuit.find_bit(q).index for q in i.qubits), (i.operation.name,))
                        for i in circuit.data)
        for outcome in (0, 1):
            state = Statevector(circuit).data
            selected = np.array([v if ((i >> 1) & 1) == outcome else 0 for i, v in enumerate(state)])
            selected /= np.linalg.norm(selected)
            rho = DensityMatrix(selected)
            conditional = history + (Event('measure', (1,), (outcome, Fraction(1, 2))),)
            for wire in (0, 1, 2):
                self.assertEqual(probability_one(conditional, wire, Budget()), outcome)
            # Reset one entangled wire without recording its random outcome.
            reset = history + (Event('reset', (0,)),)
            self.assertEqual(probability_one(reset, 0, Budget()), 0)
            self.assertEqual(probability_one(reset, 1, Budget()), Fraction(1, 2))
            after = conditional + (Event('gate', (0,), ('h',)),)
            evolved = rho.evolve(Operator(get_standard_gate_name_mapping()['h']), qargs=[0])
            self.assertAlmostEqual(float(probability_one(after, 0, Budget())), evolved.probabilities([0])[1])

    def test_nonlinear_function_ancilla_has_fair_x_measurement(self):
        history = [Event('gate', (q,), ('unsupported:arbitrary_input',)) for q in range(100)]
        for q in range(99):
            history.append(Event('gate', (q, q + 1, 100), ('ccx',)))
        history.append(Event('gate', (100,), ('h',)))
        budget = Budget()
        self.assertEqual(probability_one(tuple(history), 100, budget), Fraction(1, 2))
        self.assertLess(budget.steps, 250)

    def test_biased_rational_and_irrational_probabilities(self):
        history = (Event('gate', (0,), ('h',)), Event('gate', (1,), ('h',)),
                   Event('gate', (0, 1, 2), ('ccx',)))
        self.assertEqual(probability_one(history, 2, Budget()), Fraction(1, 4))
        history = tuple(Event('gate', (0,), (name,)) for name in ('h', 't', 'h'))
        with self.assertRaisesRegex(NotEasy, 'not rational'):
            probability_one(history, 0, Budget())

    def test_unknown_rotation_is_never_rounded_to_fair(self):
        history = (Event('gate', (0,), ('h',)), Event('gate', (0,), ('rz',)))
        self.assertEqual(probability_one(history, 0, Budget()), Fraction(1, 2))
        with self.assertRaisesRegex(NotEasy, 'unsupported gate'):
            probability_one(history + (Event('gate', (0,), ('h',)),), 0, Budget())

    def test_arbitrary_phases_preserve_the_function_ancilla_proof(self):
        history = (Event('gate', (0, 1), ('unsupported:input_state',)),
                   Event('gate', (0, 1, 2), ('ccx',)),
                   Event('gate', (2,), ('rz',)),
                   Event('gate', (2,), ('h',)))
        self.assertEqual(probability_one(history, 2, Budget()), Fraction(1, 2))


class ExpectedCostTests(unittest.TestCase):
    def test_original_integer_feedforward_and_compiled_gate_counts(self):
        source = (ROOT / 'tests/circuits/classical-feedforward.qasm').read_text()
        for basis in (None, ('x', 'h', 's', 'cx', 't', 'tdg')):
            _, program = compile_clifford_t_source_with_ast(source, optimization_level=0, basis_gates=basis)
            result = collect_dynamic_costs(program)
            self.assertEqual(result['expected-counts']['status'], 'exact')
            self.assertEqual(expected(result, 'measurements'), Fraction(3, 2))
            self.assertEqual(expected(result, 'resets'), Fraction(3, 2))
            self.assertEqual(expected(result, 't-count'), 0)
            if basis is not None:
                self.assertEqual(expected(result, 'gate-counts', 'h'), Fraction(9, 4))
                self.assertEqual(expected(result, 'gate-counts', 'x'), Fraction(1, 4))

    def test_measurement_based_uncomputation_after_actual_t_lowering(self):
        result = source_costs('''qubit[3] q; bit m;
h q[0]; h q[1]; ccx q[0],q[1],q[2];
h q[2]; m=measure q[2]; reset q[2]; if(m) { cz q[0],q[1]; }
''')
        self.assertEqual(result['expected-counts']['status'], 'exact')
        self.assertEqual(expected(result, 't-count'), 7)
        self.assertEqual(expected(result, 'cx-count'), Fraction(13, 2))

    def test_bell_outcomes_and_reused_bits_are_correlated(self):
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.h(0)
        circuit.h(1)
        circuit.measure([0, 1], [0, 1])
        with circuit.if_test((circuit.clbits[0], True)):
            with circuit.if_test((circuit.clbits[1], True)):
                circuit.t(0)
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.t(1)
        result = circuit_costs(circuit)
        self.assertEqual(expected(result, 't-count'), 1)
        self.assertEqual(result['t-count'], {'lower': 0, 'upper': 2})

    def test_rational_bias_changes_expected_correction_cost(self):
        circuit = QuantumCircuit(3, 1)
        circuit.h(0)
        circuit.h(1)
        circuit.ccx(0, 1, 2)
        circuit.measure(2, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(2)
        result = circuit_costs(circuit)
        self.assertEqual(expected(result, 'gate-counts', 't'), Fraction(1, 4))
        self.assertEqual(expected(result, 't-count'), 7 + Fraction(1, 4))

    def test_negative_controls_preserve_function_ancilla_probabilities(self):
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.append(XGate().control(1, ctrl_state=0), [0, 1])
        circuit.h(1)
        circuit.measure(1, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(0)
        self.assertEqual(expected(circuit_costs(circuit), 't-count'), Fraction(1, 2))

    def test_classical_assignments_arrays_scopes_and_fixed_loop(self):
        result = source_costs('''qubit q; bit[2] m; int[64] n=0;
for int i in [0:1] {
  h q; m[i]=measure q; reset q;
  if(m[i]) { n += 1; }
}
if(n == 2) { int n=100; t q; }
if(n == 0) { t q; }
''')
        self.assertEqual(result['expected-counts']['status'], 'exact')
        self.assertEqual(expected(result, 't-count'), Fraction(1, 2))

    def test_source_bitstrings_and_overlapping_slices_keep_bit_order(self):
        result = source_costs('''qubit q; bit[4] b = "1010"; bit[4] copy=b;
b[{0,1}]=b[{1,0}]; if(uint[4](b)==9 && uint[4](copy)==10) { t q; }
b[1:2] = "11"; if(int[4](b)==-1) { t q; }''')
        self.assertEqual(expected(result, 't-count'), 2)

    def test_source_bitwise_registers_and_signed_roundtrip(self):
        result = source_costs('''qubit q; int[4] n=-6; bit[4] b=bit[4](n);
b ^= "0011"; bit[4] c=~b; if(int[4](b)==-7 && uint[4](c)==6) { t q; }''')
        self.assertEqual(expected(result, 't-count'), 1)

    def test_source_slice_can_read_known_bits_of_a_partially_measured_register(self):
        result = source_costs('''qubit q; bit[5] b; b[4]=measure q; h q; b[1]=measure q;
bit[2] pair=b[{4,1}]; if(uint[2](pair)==2){ t q; }''')
        self.assertEqual(expected(result, 't-count'), Fraction(1, 2))

    def test_mismatched_register_width_does_not_truncate(self):
        result = source_costs('qubit q; bit[3] b="1001"; if(b[0]) { t q; }')
        self.assertIsNone(expected(result, 't-count'))
        self.assertIn('width mismatch', result['expected-counts']['reason'])

    def test_signed_integer_slices_read_and_write_twos_complement_bits(self):
        report = source_costs('''qubit q; int[8] n=-16; bit[4] hi=n[-4:-1];
n[{7,0}]="10"; if(uint[4](hi)==15 && n==113) {t q;}
n[7]=1; if(n==-15) {t q;}''')
        self.assertEqual(expected(report, 't-count'), 2)

    def test_partial_integer_preserves_only_initialized_bits(self):
        for guard, want in (('n[3]', 1), ('n[2]', None), ('n==8', None)):
            report = source_costs(f'qubit q; uint[4] n; n[3]=1; if({guard}){{t q;}}')
            self.assertEqual(expected(report, 't-count'), want)
        report = source_costs('qubit q; int[4] n; n[0:3]="1001"; if(n==-7) {t q;}')
        self.assertEqual(expected(report, 't-count'), 1)

    def test_switch_reads_a_bit_slice_after_measurement(self):
        report = source_costs('''qubit q; uint[4] n=0; bit b; h q; b=measure q; n[3]=b;
switch(n[{0,3}]) { case 2 { t q; } default { h q; } }''')
        self.assertEqual(expected(report, 't-count'), Fraction(1, 2))

    def test_conditional_break_continue_and_switch(self):
        result = source_costs('''qubit q; bit b; int n=0;
for int i in [0:2] {
  h q; b=measure q; reset q;
  if(b) { break; }
  n += 1; continue; t q;
}
switch(n) { case 0 { t q; } case 1 { t q; t q; } default { h q; } }
''')
        self.assertEqual(expected(result, 'measurements'), Fraction(7, 4))
        self.assertEqual(expected(result, 't-count'), 1)

    def test_circuit_classical_store_and_nontrivial_block_wire_mapping(self):
        circuit = QuantumCircuit(4, 3)
        circuit.h(3)
        circuit.measure(3, 2)
        circuit.store(circuit.clbits[0], expr.logic_not(circuit.clbits[2]))
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(1)
            circuit.measure(3, 1)
            with circuit.if_test((circuit.clbits[1], True)):
                circuit.t(0)
        self.assertEqual(expected(circuit_costs(circuit), 't-count'), Fraction(1, 2))

    def test_separately_constructed_blocks_remap_wires_and_bits(self):
        circuit = QuantumCircuit(4, 3)
        circuit.h(3)
        circuit.measure(3, 2)
        body = QuantumCircuit(2, 2)
        body.measure(0, 1)
        with body.if_test((body.clbits[1], True)):
            body.t(1)
        circuit.if_else((circuit.clbits[2], True), body, None, [3, 1], [2, 0])
        self.assertEqual(expected(circuit_costs(circuit), 't-count'), Fraction(1, 2))

    def test_adaptive_quantum_corrections_match_exhaustive_statevectors(self):
        # Enumerate physical outcome probabilities independently of the sparse
        # Pauli implementation, including feedback before the next measurement.
        rng = np.random.default_rng(719)
        mapping = get_standard_gate_name_mapping()
        for _ in range(12):
            circuit = QuantumCircuit(2, 1)
            states = [(1.0, Statevector.from_label('00'), 0)]
            for stage in range(3):
                for _ in range(3):
                    name = str(rng.choice(['h', 's', 'sx', 'cx']))
                    wires = [0, 1] if name == 'cx' else [int(rng.integers(2))]
                    operation = mapping[name]
                    circuit.append(operation, wires)
                    states = [(p, state.evolve(operation, qargs=wires), cost) for p, state, cost in states]
                wire = int(rng.integers(2))
                circuit.measure(wire, 0)
                with circuit.if_test((circuit.clbits[0], True)):
                    circuit.x(1 - wire)
                    circuit.s(wire)
                children = []
                for probability, state, cost in states:
                    for outcome in (0, 1):
                        vector = np.array([amplitude if ((i >> wire) & 1) == outcome else 0
                                           for i, amplitude in enumerate(state.data)])
                        p = float(np.vdot(vector, vector).real)
                        if p < 1e-12:
                            continue
                        projected = Statevector(vector / np.sqrt(p))
                        if outcome:
                            projected = projected.evolve(mapping['x'], [1 - wire]).evolve(mapping['s'], [wire])
                        children.append((probability * p, projected, cost + 2 * outcome))
                states = children
            result = circuit_costs(circuit)
            self.assertAlmostEqual(float(expected(result, 'gate-count')),
                                   9 + sum(p * cost for p, _, cost in states))

    def test_qiskit_index_reads_and_writes_only_the_selected_register_bit(self):
        circuit = QuantumCircuit(1, 6)
        reg = circuit.cregs[0]
        circuit.h(0)
        circuit.measure(0, reg[3])
        circuit.store(expr.index(reg, 1), expr.index(reg, 3))
        with circuit.if_test(expr.index(reg, 1)):
            circuit.t(0)
        self.assertEqual(expected(circuit_costs(circuit), 't-count'), Fraction(1, 2))

    def test_partially_initialized_uint_has_only_its_written_bits(self):
        from qiskit.circuit.classical import types
        for selector, want in ((0, 1), (1, None)):
            circuit = QuantumCircuit(1)
            word = expr.Var.new('word', types.Uint(2))
            circuit.add_uninitialized_var(word)
            circuit.store(expr.index(word, 0), True)
            with circuit.if_test(expr.index(word, selector)):
                circuit.t(0)
            self.assertEqual(expected(circuit_costs(circuit), 't-count'), want)

    def test_uint_bit_stores_can_initialize_and_then_overwrite_a_word(self):
        from qiskit.circuit.classical import types
        circuit = QuantumCircuit(1)
        word = expr.Var.new('word', types.Uint(2))
        circuit.add_uninitialized_var(word)
        circuit.store(expr.index(word, 1), True)
        circuit.store(expr.index(word, 0), False)
        with circuit.if_test(expr.equal(word, 2)):
            circuit.t(0)
        circuit.store(expr.index(word, 1), False)
        with circuit.if_test(expr.equal(word, 0)):
            circuit.t(0)
        self.assertEqual(expected(circuit_costs(circuit), 't-count'), 2)

    def test_measured_uint_arithmetic_and_shifts_control_feedback(self):
        from qiskit.circuit.classical import types
        width = types.Uint(4)
        for operation, left, right, wanted in (
                (expr.add, 4, 3, 8), (expr.sub, 7, 3, 5), (expr.mul, 2, 3, 9),
                (expr.div, 5, 3, 2), (expr.shift_left, 8, 1, 2), (expr.shift_right, 1, 1, 1)):
            with self.subTest(operation=operation.__name__):
                circuit = QuantumCircuit(1, 1)
                circuit.h(0)
                circuit.measure(0, 0)
                measured = expr.cast(circuit.clbits[0], width)
                value = operation(expr.add(measured, left), right)
                with circuit.if_test(expr.equal(value, wanted)):
                    circuit.t(0)
                self.assertEqual(expected(circuit_costs(circuit), 't-count'), Fraction(1, 2))

    def test_uint_out_of_range_arithmetic_and_very_large_shifts(self):
        from qiskit.circuit.classical import types
        value = expr.Value(15, types.Uint(4))
        for op, reason in ((expr.add(value, 1), 'width'), (expr.sub(2, value), 'width'),
                           (expr.mul(value, 2), 'width'), (expr.div(value, 0), 'zero'),
                           (expr.shift_left(value, 1 << 80), None), (expr.shift_right(value, 1 << 80), None)):
            with self.subTest(op=op):
                circuit = QuantumCircuit(1)
                with circuit.if_test(expr.equal(op, 0)):
                    circuit.t(0)
                result = circuit_costs(circuit)
                self.assertEqual(expected(result, 't-count'), 1 if reason is None else None)
                if reason:
                    self.assertIn(reason, result['expected-counts']['reason'])

    def test_qiskit_counted_loop_retains_measurement_correlations(self):
        circuit = QuantumCircuit(1, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        with circuit.for_loop(range(4)):
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.t(0)
        self.assertEqual(expected(circuit_costs(circuit), 't-count'), 2)

    def test_unknown_input_and_irrational_probability_keep_bounds(self):
        for prefix, reason in (('', 'unknown'), ('h q; t q; h q; b=measure q;', 'not rational')):
            result = source_costs('qubit q; bit b; ' + prefix + ' if(b) { t q; }')
            self.assertIsNone(expected(result, 't-count'))
            self.assertIn(reason, result['expected-counts']['reason'])
            self.assertIsNotNone(expected(result, 'measurements'))
            self.assertIsNone(result['depth'])
            self.assertIsNone(result['t-depth'])

    def test_irrational_guard_preserves_unrelated_expected_metrics(self):
        from qiskit_qasm3_import import parse
        # P(a) = (1-cos(pi/4))/2. The CX is guarded by a separate fair bit.
        for ordering in ('a=measure q[0]; if(a){t q[2];} b=measure q[1];',
                         'a=measure q[0]; b=measure q[1]; if(a){t q[2];}'):
            source = HEADER + ('qubit[4] q; bit a; bit b; h q[0]; t q[0]; h q[0]; h q[1]; ' +
                               ordering + ' if(b){cx q[2],q[3];}')
            for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
                self.assertEqual(expected(report, 'cx-count'), Fraction(1, 2))
                self.assertIsNone(expected(report, 't-count'))
                self.assertIsNone(expected(report, 'gate-count'))
                self.assertIn('not rational', report['expected-counts']['reason'])

    def test_equal_arms_cost_the_same_with_an_unresolved_probability(self):
        source = HEADER + """qubit[3] q; bit a; bit b; h q[0]; t q[0]; h q[0]; a=measure q[0];
if(a){x q[2];} else {z q[2];} h q[1]; b=measure q[1]; if(b){t q[2];}"""
        result = collect_dynamic_costs(openqasm3.parse(source))
        self.assertIsNone(expected(result, 'gate-counts', 'x'))
        self.assertEqual(expected(result, 't-count'), Fraction(3, 2))
        self.assertEqual(expected(result, 'gate-count'), Fraction(11, 2))

    def test_complementary_terminal_corrections_cancel_unknown_odds(self):
        result = source_costs('''qubit[3] q; bit a; bit b; h q[0]; t q[0]; h q[0]; h q[1];
a=measure q[0]; b=measure q[1]; if(a){t q[2];} if(!a){t q[2];} if(b){t q[2];}''')
        self.assertEqual(result['expected-counts']['status'], 'exact')
        self.assertEqual(expected(result, 't-count'), Fraction(5, 2))

    def test_same_named_custom_gate_cannot_masquerade_as_h(self):
        body = QuantumCircuit(1)
        body.x(0)
        fake_h = body.to_gate()
        fake_h.name = 'h'
        circuit = QuantumCircuit(1, 1)
        circuit.append(fake_h, [0])
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(0)
        result = circuit_costs(circuit)
        self.assertIsNone(expected(result, 't-count'))
        self.assertIn('unsupported:h', result['expected-counts']['reason'])

    def test_unknown_instructions_are_not_assumed_to_be_unitary(self):
        circuit = QuantumCircuit(2, 1)
        circuit.append(Instruction('opaque', 1, 0, []), [1])
        circuit.h(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(0)
        result = circuit_costs(circuit)
        self.assertIsNone(expected(result, 'gate-counts', 't'))
        self.assertIn('unsupported quantum instruction', result['expected-counts']['reason'])


class ExpectedCostBudgetTests(unittest.TestCase):
    def test_fixed_bounds_skip_execution_even_for_huge_loops(self):
        result = {'width': 1000000, 't-count': {'lower': 10**12, 'upper': 10**12}, 'gate-counts': {}}
        def unexpected(_):
            self.fail('fixed costs must not invoke the executor')
        attach_expected_counts(result, unexpected)
        self.assertEqual(expected(result, 't-count'), 10**12)

    def test_unsupported_loops_are_rejected_before_probability_queries(self):
        program = openqasm3.parse(HEADER + 'qubit q; bit b; h q; b=measure q; while(b) { t q; }')
        with patch('qasmviz_expected.probability_one', side_effect=AssertionError('probability queried')):
            with self.assertRaisesRegex(NotEasy, 'WhileLoop'):
                SourceExecutor(program, Budget()).run()
            circuit = QuantumCircuit(1, 1)
            circuit.h(0)
            circuit.measure(0, 0)
            with circuit.while_loop((circuit.clbits[0], True)):
                circuit.t(0)
            with self.assertRaisesRegex(NotEasy, 'while loop'):
                CircuitExecutor(circuit, _dynamic_t_cost, Budget()).run()
            program = openqasm3.parse(HEADER + 'qubit q; bit b; h q; b=measure q; for int i in [0:1000000000000] { if(b) { t q; } }')
            with self.assertRaisesRegex(NotEasy, 'iteration limit'):
                SourceExecutor(program, Budget()).run()

    def test_wide_measurements_only_branch_on_observed_bits(self):
        for decl in ('bit[n] b = measure q;', 'bit[n] b; b = measure q;'):
            source = HEADER + 'const int n=24; qubit[n] q; h q; ' + decl + ' if(b[0]) { t q[0]; }'
            result = collect_dynamic_costs(openqasm3.parse(source))
            self.assertEqual(expected(result, 'measurements'), 24)
            self.assertEqual(expected(result, 't-count'), Fraction(1, 2))
            self.assertEqual(result['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 2})

    def test_measurement_slices_preserve_source_and_destination_order(self):
        source = HEADER + """qubit[5] q; bit[4] b; x q[4]; let pair=q[{4,1}];
b[{2,0}]=measure pair; if(b[2]) { t q[0]; } if(b[0]) { t q[0]; t q[0]; }"""
        report = collect_dynamic_costs(openqasm3.parse(source))
        self.assertEqual(expected(report, 't-count'), 1)
        self.assertEqual(expected(report, 'measurements'), 2)

    def test_unread_measurement_inside_a_feedback_window_dephases(self):
        source = HEADER + """qubit[3] q; bit a; bit b; bit unused; h q[1]; a=measure q[0];
unused=measure q[1]; if(a) { t q[2]; } h q[1]; b=measure q[1]; if(b){ t q[2]; }"""
        from qiskit_qasm3_import import parse
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(expected(report, 't-count'), Fraction(1, 2))
            self.assertEqual(expected(report, 'measurements'), 3)

    def test_wide_readout_bank_with_many_live_corrections(self):
        source = HEADER + 'qubit[24] q; qubit target; bit[24] b; h q; b=measure q;'
        source += ' '.join(f'if(b[{i}]){{t target;}}' for i in range(24))
        from qiskit_qasm3_import import parse
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(expected(report, 't-count'), 12)
            self.assertEqual(expected(report, 'measurements'), 24)
            self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 12, 'denominator': 1})

    def test_terminal_feedback_keeps_correlations_and_intervening_measurement_backaction(self):
        source = HEADER + """qubit[2] q; bit a; bit b; bit c; h q[0]; cx q[0],q[1];
a=measure q[0]; h q[0]; b=measure q[0]; c=measure q[1];
if(a){t q[0];} if(b){t q[0];} if(!c){t q[0]; t q[0];}"""
        from qiskit_qasm3_import import parse
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(expected(report, 't-count'), 2)
            self.assertEqual(expected(report, 'measurements'), 3)

    def test_interpreter_discards_a_wide_readout_without_splitting_paths(self):
        # The integer store selects the classical interpreter. Measuring q
        # is still a dephasing channel, even when no result is assigned.
        source = HEADER + """qubit[40] q; int n=1; bit b; h q; measure q;
h q[0]; b=measure q[0]; if(b && n==1){t q[1];}"""
        program = openqasm3.parse(source)
        budget = Budget()
        paths = SourceExecutor(program, budget).run()
        self.assertEqual(len(paths), 2)
        self.assertEqual(budget.paths, 2)
        report = collect_dynamic_costs(program)
        self.assertEqual(expected(report, 'measurements'), 41)
        self.assertEqual(expected(report, 't-count'), Fraction(1, 2))

    def test_large_deterministic_vector_measurement_preserves_bit_order(self):
        source = HEADER + """qubit[160] q; bit[160] b; int n=1; x q[159]; b=measure q;
if(b[159] && !b[0] && n==1){t q[0];}"""
        report = collect_dynamic_costs(openqasm3.parse(source))
        self.assertEqual(expected(report, 't-count'), 1)
        self.assertEqual(expected(report, 'measurements'), 160)

    def test_sparse_register_writes_do_not_scan_untouched_bits(self):
        writes = ' '.join(f'b[{i}]=1;' for i in range(120))
        work = []
        for size in (128, 4096):
            source = HEADER + f'qubit q; bit[{size}] b; bit m; h q; m=measure q; ' + writes
            source += ' if(m){b[0]=0;} if(b[0] && b[119]){t q;}'
            budget = Budget()
            paths = SourceExecutor(openqasm3.parse(source), budget).run()
            self.assertEqual(sum(p.probability * p.counts.get('t-count', 0) for p in paths), Fraction(1, 2))
            work.append(budget.steps)
        self.assertEqual(work[0], work[1])

    def test_classical_register_width_is_independent_of_qubit_limit(self):
        program = openqasm3.parse(HEADER + 'qubit q; bit[8] b="10000000"; if(b[7]){t q;}')
        path, = SourceExecutor(program, Budget(Limits(qubits=1, integer_bits=8))).run()
        self.assertEqual(path.counts['t-count'], 1)

    def test_path_limit_discards_partial_totals(self):
        circuit = QuantumCircuit(1, 8)
        for i, bit in enumerate(circuit.clbits):
            circuit.h(0)
            circuit.measure(0, bit)
            circuit.reset(0)
            if i == 1:
                with circuit.if_test((circuit.clbits[0], True)):
                    circuit.h(0)
        # Earlier feedback changes a later measurement, and all eight stay live.
        for bit in circuit.clbits:
            with circuit.if_test((bit, True)):
                circuit.t(0)
        result = circuit_costs(circuit)
        self.assertIsNone(expected(result, 't-count'))
        self.assertEqual(expected(result, 'measurements'), 8)
        self.assertIn('limit reached', result['expected-counts']['reason'])

    def test_each_quantum_limit_is_checked_before_growth(self):
        history = tuple(Event('gate', (0,), (name,)) for name in ('h', 't', 'h'))
        budget = Budget(Limits(steps=1))
        with self.assertRaisesRegex(NotEasy, 'work limit'):
            probability_one(history, 0, budget)
        self.assertLessEqual(budget.steps, 1)
        with self.assertRaisesRegex(NotEasy, 'expression limit'):
            probability_one(history, 0, Budget(Limits(terms=1)))
        path = Path()
        with self.assertRaisesRegex(NotEasy, 'history limit'):
            gate(path, 'h', (0,), Budget(Limits(history=0)), 0)
        self.assertEqual(path.history, ())

    def test_long_history_is_allowed_but_huge_loops_still_stop(self):
        circuit = QuantumCircuit(1, 1)
        for _ in range(513):
            circuit.h(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(0)
        result = circuit_costs(circuit)
        self.assertEqual(result['expected-counts']['status'], 'exact')
        self.assertEqual(expected(result, 't-count'), Fraction(1, 2))
        circuit = QuantumCircuit(1, 1)
        with circuit.for_loop(range(10**12)):
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.t(0)
        result = circuit_costs(circuit)
        self.assertIn('iteration limit', result['expected-counts']['reason'])

    def test_cli_text_and_json_have_expected_counts_but_no_expected_depth(self):
        source = HEADER + 'qubit q; bit b; h q; b=measure q; if(b) { t q; }'
        for flags in (['--json'], ['--clifford-t', '--json'], ['--clifford-t-ext=[s,sx,cz]', '--json'], ['--cost']):
            process = subprocess.run([sys.executable, str(ROOT / 'qasmviz.py'), *flags], input=source,
                                     text=True, capture_output=True, timeout=30)
            self.assertEqual(process.returncode, 0, process.stderr)
            if '--json' in flags:
                result = json.loads(process.stdout)
                self.assertEqual(expected(result, 't-count'), Fraction(1, 2))
                self.assertNotIn('depth', result['expected-counts'])
            else:
                self.assertIn('E[t-count]: 0 + 1/2  [0..1]', process.stdout)
                self.assertIn('E[depth]: 2 + 1/2  [2..3]', process.stdout)


if __name__ == '__main__':
    unittest.main()
