from contextlib import redirect_stdout
from io import StringIO
import unittest

import openqasm3
from qiskit_qasm3_import import parse

from qasmviz_dynamic_costs import collect_dynamic_costs, print_dynamic_costs
from qasmviz_qasm3 import compile_clifford_t_source_with_ast
from test_expected_costs import circuit_costs, HEADER, ROOT


class DynamicDepthTests(unittest.TestCase):
    def test_adder_has_t_depth_18_on_every_path(self):
        source = (ROOT / 'tests/circuits/adder-31.qasm').read_text()
        _, compiled = compile_clifford_t_source_with_ast(source, optimization_level=0)
        for report in (collect_dynamic_costs(compiled), circuit_costs(parse(source))):
            self.assertEqual(report['t-depth'], 18)
            self.assertEqual(report['t-count'], {'lower': 36, 'upper': 36})

    def test_barriers_synchronize_only_their_operands(self):
        for operands, answer in (('q[0]', 2), ('q[0],q[1]', 3)):
            source = ('qubit[2] q; bit b; t q[0]; t q[0]; barrier ' + operands +
                      '; t q[1]; b=measure q[0]; if(b) { x q[1]; }')
            for report in (collect_dynamic_costs(openqasm3.parse(HEADER + source)),
                           circuit_costs(parse(HEADER + source))):
                self.assertEqual(report['t-depth'], answer)

    def test_equal_t_counts_on_different_critical_paths_do_not_prove_equal_depths(self):
        source = '''qubit[2] q; bit b; t q[0]; b=measure q[1];
if(b) { t q[0]; } else { t q[1]; }'''
        report = collect_dynamic_costs(openqasm3.parse(HEADER + source))
        self.assertEqual(report['t-count'], {'lower': 2, 'upper': 2})
        self.assertIsNone(report['t-depth'])

    def test_large_classical_loop_with_no_t_gates_has_zero_t_depth(self):
        source = 'qubit q; for int i in [0:1000000000000] { h q; }'
        self.assertEqual(collect_dynamic_costs(openqasm3.parse(HEADER + source))['t-depth'], 0)

    def test_feedback_waits_for_the_measurement_even_on_a_skipped_target(self):
        # q[1] cannot pass the guarded instruction until b is available.
        # q[2] has four independent layers that overlap this work.
        source = '''qubit[3] q; bit b; h q[0]; h q[0]; b=measure q[0];
if(b) { x q[1]; } x q[1]; h q[2]; h q[2]; h q[2]; h q[2];'''
        for report in (collect_dynamic_costs(openqasm3.parse(HEADER + source)),
                       circuit_costs(parse(HEADER + source))):
            self.assertEqual(report['depth-bounds']['depth'], {'lower': 4, 'upper': 5})
            self.assertEqual(report['depth-bounds']['t-depth'], {'lower': 0, 'upper': 0})

    def test_correlated_guards_get_conservative_depth_bounds(self):
        source = '''qubit[2] q; bit b; h q[0]; b=measure q[0];
if(b) { t q[0]; t q[0]; } if(!b) { t q[1]; t q[1]; }'''
        report = collect_dynamic_costs(openqasm3.parse(HEADER + source))
        for name, truth in (('depth', 4), ('t-depth', 2)):
            self.assertLessEqual(report['depth-bounds'][name]['lower'], truth)
            self.assertGreaterEqual(report['depth-bounds'][name]['upper'], truth)

    def test_explicit_delay_stops_unit_layer_analysis(self):
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.delay(12, 1)
            circuit.x(1)
        report = circuit_costs(circuit)
        self.assertNotIn('depth-bounds', report)
        self.assertIsNone(report['depth'])

    def test_expected_depth_of_one_optional_t_layer(self):
        source = HEADER + 'qubit[2] q; bit b; h q[0]; b=measure q[0]; if(b) { t q[1]; }'
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['expected-depths'], {'initial-state': 'zero',
                'depth': {'numerator': 5, 'denominator': 2},
                't-depth': {'numerator': 1, 'denominator': 2}})
            output = StringIO()
            with redirect_stdout(output):
                print_dynamic_costs(report)
            self.assertIn('Expected logical depth (qubits initially zero):\n  depth: 2 + 1/2',
                          output.getvalue())

    def test_reused_guard_can_add_correlated_layers(self):
        source = HEADER + """qubit q; bit b; h q; b=measure q;
if(b) { t q; } if(b) { t q; } if(!b) { t q; }"""
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 2})

    def test_only_the_variable_metric_gets_an_expected_depth(self):
        source = HEADER + 'qubit q; bit b; b=measure q; if(b) { x q; }'
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['expected-depths'], {'initial-state': 'zero',
                'depth': {'numerator': 1, 'denominator': 1}})

    def test_competing_paths_do_not_take_the_maximum_of_marginal_means(self):
        from qasmviz_depth import circuit_depth_stream
        from qasmviz_depth_mean import expected_depth
        from qasmviz_expected import Budget
        from qasmviz_expected_stream import Sample
        from fractions import Fraction
        from qasmviz import _dynamic_t_cost
        source = HEADER + """qubit[2] q; bit a; bit b; h q[0]; h q[1];
a=measure q[0]; if(a) { t q[0]; } b=measure q[1]; if(b) { t q[1]; }"""
        budget = Budget()
        items = circuit_depth_stream(parse(source), _dynamic_t_cost, budget)
        marginals = {item: Fraction(1, 2) for item in items if isinstance(item, Sample)}
        self.assertIsNone(expected_depth(items, 't-depth', marginals, budget))

    def test_adder_critical_path_grows_by_one_per_taken_correction(self):
        source = (ROOT / 'tests/circuits/adder-31.qasm').read_text()
        circuit = parse(source)
        operations = []
        for inst in circuit.data:
            wires = tuple(circuit.find_bit(q).index for q in inst.qubits)
            key = circuit.find_bit(inst.clbits[0]).index if inst.clbits else None
            operations.append((inst.operation.name, wires, key))
        # Independently schedule each of the 512 possible correction patterns.
        # The path length is affine in the nine bits, so their marginals suffice.
        for mask in range(512):
            for two_qubit, base in ((False, 135), (True, 88)):
                clocks, ready = [0] * 31, [0] * 9
                for gate, wires, key in operations:
                    layer = max(clocks[q] for q in wires)
                    if gate == 'if_else':
                        # Each branch consists of a single controlled phase.
                        layer = max(layer, ready[key]) + ((mask >> key) & 1)
                    else:
                        layer += int(not two_qubit or len(wires) == 2)
                        if gate == 'measure':
                            ready[key] = layer
                    for q in wires:
                        clocks[q] = layer
                self.assertEqual(max(clocks), base + mask.bit_count())
        self.assertEqual(circuit_costs(circuit)['expected-depths'], {'initial-state': 'zero',
                         'depth': {'numerator': 279, 'denominator': 2},
                         '2q-depth': {'numerator': 185, 'denominator': 2}})

    def test_maximum_of_two_parallel_paths_uses_the_joint_law(self):
        for prep, numerator, denominator in (('h q[1];', 3, 4), ('cx q[0],q[1];', 1, 2),
                                              ('cx q[0],q[1]; x q[1];', 1, 1)):
            source = HEADER + ('qubit[2] q; bit a; bit b; h q[0]; ' + prep +
                               'a=measure q[0]; b=measure q[1]; if(a){t q[0];} if(b){t q[1];}')
            for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
                self.assertEqual(report['expected-depths']['t-depth'],
                                 {'numerator': numerator, 'denominator': denominator})

    def test_joint_depth_treats_overwritten_results_as_distinct_samples(self):
        source = HEADER + """qubit[2] q; bit b; h q[0]; h q[1]; b=measure q[0];
if(b){t q[0];} b=measure q[1]; if(b){t q[1];}"""
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 3, 'denominator': 4})

    def test_joint_depth_rejects_four_live_samples_before_quantum_work(self):
        from unittest.mock import patch
        from qasmviz_depth_mean import small_path_means
        from qasmviz_expected import Budget, NotEasy
        from qasmviz_expected_stream import Choice, Quantum, Sample
        branch = Quantum((), {})
        items = [Sample(i, i) for i in range(4)] + [Choice(i, (branch, branch)) for i in range(4)]
        with patch('qasmviz_expected.measure', side_effect=AssertionError('unnecessary probability query')):
            with self.assertRaisesRegex(NotEasy, 'too many measurements'):
                small_path_means(items, ['depth'], Budget())

    def test_count_and_depth_share_one_proof_per_observed_measurement(self):
        from unittest.mock import patch
        from qasmviz_expected_stream import _probability
        source = (ROOT / 'tests/circuits/adder-31.qasm').read_text()
        with patch('qasmviz_expected_stream._probability', wraps=_probability) as queries:
            result = circuit_costs(parse(source))
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 279, 'denominator': 2})
        self.assertEqual(queries.call_count, 9)

    def test_probability_reuse_distinguishes_overwrites_across_barriers(self):
        source = HEADER + """qubit q; bit b; x q; b=measure q; if(b){t q;} barrier q;
reset q; b=measure q; if(b){t q; t q;}"""
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['expected-depths']['t-depth'], {'numerator': 1, 'denominator': 1})

    def test_expected_two_qubit_depth_includes_feedback_but_excludes_barriers(self):
        source = HEADER + """qubit[5] q; bit b; h q[0]; cx q[0],q[1]; b=measure q[0];
barrier q[2],q[3]; if(b) { cz q[2],q[3]; } cx q[3],q[4];"""
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['depth-bounds']['2q-depth'], {'lower': 2, 'upper': 3})
            self.assertEqual(report['expected-depths']['2q-depth'], {'numerator': 5, 'denominator': 2})

    def test_parallel_two_qubit_gates_share_a_layer(self):
        source = HEADER + """qubit[5] q; bit b; cx q[0],q[1]; cz q[2],q[3]; b=measure q[4];
if(b){h q[1];}"""
        for report in (collect_dynamic_costs(openqasm3.parse(source)), circuit_costs(parse(source))):
            self.assertEqual(report['2q-depth'], 1)
            self.assertNotIn('2q-depth', report.get('expected-depths', {}))

    def test_compiled_adder_expected_depth_uses_shared_correction_bits(self):
        source = (ROOT / 'tests/circuits/adder-31.qasm').read_text()
        text, program = compile_clifford_t_source_with_ast(source, optimization_level=3)
        circuit = parse(text)
        ops = []
        for inst in circuit.data:
            wires = [circuit.find_bit(q).index for q in inst.qubits]
            bit = circuit.find_bit(inst.clbits[0]).index if inst.clbits else None
            block_wires = []
            if inst.operation.name == 'if_else':
                block, = inst.operation.blocks
                block_wires = [[wires[block.find_bit(q).index] for q in gate.qubits]
                               for gate in block.data if gate.qubits]
            ops.append((inst.operation.name, wires, bit, block_wires))
        for mask in range(512):
            ready, clock = [0] * 9, [0] * 31
            for gate, wires, bit, block in ops:
                if gate == 'if_else':
                    for q in {q for qs in block for q in qs}:
                        clock[q] = max(clock[q], ready[bit])
                    if (mask >> bit) & 1:
                        for qs in block:
                            finish = 1 + max(clock[q] for q in qs)
                            for q in qs:
                                clock[q] = finish
                elif wires:
                    finish = 1 + max(clock[q] for q in wires)
                    for q in wires:
                        clock[q] = finish
                    if gate == 'measure':
                        ready[bit] = finish
            self.assertEqual(max(clock), 135 + 4 * mask.bit_count() + (mask >> 8))
        report = collect_dynamic_costs(program)
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 307, 'denominator': 2})


class SingleWireDepthTests(unittest.TestCase):
    def test_original_nested_integer_feedback_has_exact_serial_mean(self):
        from pathlib import Path
        from qasmviz_source_costs import original_costs
        source = (Path(__file__).parent / 'conformance/classical-dataflow.qasm').read_text()
        report = original_costs(openqasm3.parse(source))
        # The first measurement ends a 4-layer or 7-layer execution.
        self.assertEqual(report['expected-depths']['depth'], {'numerator': 11, 'denominator': 2})
        self.assertEqual(report['t-depth'], 0)

    def test_single_wire_geometric_retry_has_finite_mean_and_unbounded_depth(self):
        from qiskit import QuantumCircuit
        from test_expected_costs import circuit_costs, source_costs
        circuit = QuantumCircuit(1, 1)
        circuit.store(circuit.clbits[0], False)
        with circuit.while_loop((circuit.clbits[0], False)):
            circuit.reset(0)
            circuit.h(0)
            circuit.measure(0, 0)
        source = 'qubit q; bit b=false; while(!b){reset q; h q; b=measure q;}'
        for rep in (source_costs(source), circuit_costs(circuit)):
            self.assertEqual(rep['expected-depths']['depth'], {'numerator': 6, 'denominator': 1})
            self.assertIsNone(rep['depth-bounds']['depth']['upper'])

    def test_timed_operations_do_not_get_a_serial_depth_from_gate_counts(self):
        from qiskit import QuantumCircuit
        from test_expected_costs import circuit_costs
        circuit = QuantumCircuit(1, 1)
        circuit.delay(500, 0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.t(0)
        self.assertIsNone(circuit_costs(circuit)['depth'])

    def test_shared_physical_wires_prove_depth_with_integer_control(self):
        from qasmviz_source_costs import original_costs
        source = HEADER + """qubit[3] q; int i; bit b; h q[0]; b=measure q[0]; i=int(b)+1;
if(i>1){cx q[0],q[1]; cx q[0],q[2]; t q[0];}"""
        result = original_costs(openqasm3.parse(source))
        self.assertEqual(result['expected-depths']['depth'], {'numerator': 7, 'denominator': 2})
        self.assertEqual(result['expected-depths']['2q-depth'], {'numerator': 1, 'denominator': 1})

    def test_only_two_qubit_layers_are_serial_with_disjoint_one_qubit_work(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.classical import expr, types
        from qasmviz_source_costs import original_costs
        source = HEADER + """qubit[4] q; bit m; int i; h q[0]; m=measure q[0]; i=int(m)+1;
h q[3]; t q[3]; if(i>1){cx q[0],q[1]; cx q[2],q[0]; t q[1];}"""
        circ = QuantumCircuit(4, 1)
        circ.h(0)
        circ.measure(0, 0)
        circ.h(3)
        circ.t(3)
        with circ.if_test(expr.equal(expr.add(expr.cast(circ.clbits[0], types.Uint(3)), 1), 2)):
            circ.cx(0, 1)
            circ.cx(2, 0)
            circ.t(1)
        for report in (original_costs(openqasm3.parse(source)), circuit_costs(circ)):
            self.assertEqual(report['expected-depths']['2q-depth'], {'numerator': 1, 'denominator': 1})
            self.assertNotIn('t-depth', report['expected-depths'])
            self.assertNotIn('depth', report['expected-depths'])

    def test_overlapping_blocks_use_outer_wires_for_the_serial_proof(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit.classical import expr, types
        circ = QuantumCircuit(4, 1)
        circ.h(3)
        circ.measure(3, 0)
        branch = QuantumCircuit(2)
        branch.cx(0, 1)
        for operands in ([1, 2], [3, 1]):
            circ.if_else(expr.equal(expr.add(expr.cast(circ.clbits[0], types.Uint(3)), 1), 2), branch, None, operands, [])
        result = circuit_costs(circ)
        self.assertEqual(result['expected-depths']['2q-depth'], {'numerator': 1, 'denominator': 1})
