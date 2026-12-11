"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink-model-index and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.
"""
import pytest

from model_index import build, graph

OID = 'aa' * 32
BEHAVIOR_IO = {'inputs': {'new_img': {'type': 2, 'shape': [2, 6, 128, 256]}, 'desire': {'type': 1, 'shape': [8]},
                          'traffic_convention': {'type': 1, 'shape': [1, 2]}, 'action_t': {'type': 1, 'shape': [1, 2]},
                          'behavior_cond': {'type': 1, 'shape': [1, 1]}, 'state_feat_q': {'type': 1, 'shape': [128, 1, 16384]}},
               'outputs': ['outputs', 'next_state_feat_q']}

# comma's modeld at the behavior-conditioning commits, cut to what writes the input
MODELD = '''
import os
BEHAVIOR_COND = float(os.getenv('BEHAVIOR_COND', '1.0'))

class ModelState:
  def pack_inputs(self):
    if 'behavior_cond' in self.npy:
      self.npy['behavior_cond'][:] = BEHAVIOR_COND

  def run(self, inputs):
    self.npy['traffic_convention'][:] = inputs['traffic_convention']
    if 'behavior_cond' in self.npy and 'behavior_cond' in inputs:
      self.npy['behavior_cond'][:] = inputs['behavior_cond']

  def warmup(self):
    self.packed_input[:] = 0
    if 'behavior_cond' in self.npy:
      self.npy['behavior_cond'][:] = BEHAVIOR_COND
'''


def onnx_tail(inputs: dict, outputs: list[str]) -> bytes:
  onnx = pytest.importorskip('onnx')
  from onnx import TensorProto, helper
  import numpy as np
  graph_ = helper.make_graph(
    [helper.make_node('Identity', ['x'], [outputs[0]])], 'g',
    [helper.make_tensor_value_info(n, t, s) for n, (t, s) in inputs.items()],
    [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in outputs],
    # an initializer big enough that the inputs come well after the margin
    initializer=[onnx.numpy_helper.from_array(np.arange(40_000, dtype=np.float32), 'w')])
  model = helper.make_model(graph_, opset_imports=[helper.make_opsetid('', 17)])
  model.metadata_props.add(key='output_slices', value='x')
  return model.SerializeToString()


def test_the_inputs_are_read_from_the_tail_alone():
  from onnx import TensorProto
  data = onnx_tail({'x': (TensorProto.FLOAT, [1]), 'behavior_cond': (TensorProto.FLOAT, [1, 1]), 'new_img': (TensorProto.UINT8, [2, 6, 8, 16])},
                   ['outputs', 'next_x'])
  start, io = graph.parse_tail(data[-20_000:])
  assert list(io['inputs']) == ['x', 'behavior_cond', 'new_img']
  assert io['inputs']['behavior_cond'] == {'type': 1, 'shape': [1, 1]}
  assert io['inputs']['new_img'] == {'type': 2, 'shape': [2, 6, 8, 16]}
  assert io['outputs'] == ['outputs', 'next_x']
  # a window that cuts into the input list starts at a later input, and so too close to its own start to trust
  late = graph.parse_tail(data[-(len(data) - data.rfind(b'behavior_cond') + 4):])
  assert late is None or late[0] < graph.MARGIN


def test_a_window_holding_no_graph_tail_finds_nothing():
  assert graph.parse_tail(bytes(range(256)) * 64) is None


def test_extra_inputs_are_what_jetlink_does_not_feed():
  assert list(graph.extra_inputs(BEHAVIOR_IO)) == ['behavior_cond']
  queued = {'inputs': {n: {'type': 10, 'shape': [1]} for n in graph.QUEUED_INPUTS}, 'outputs': ['outputs']}
  assert graph.extra_inputs(queued) == {}


@pytest.mark.parametrize('info, why', [
  ({'type': 1, 'shape': [1, 1]}, None),
  ({'type': 10, 'shape': [graph.MAX_EXTRA_ELEMENTS]}, None),
  ({'type': 1, 'shape': [graph.MAX_EXTRA_ELEMENTS + 1]}, 'more than'),
  ({'type': 2, 'shape': [1, 3, 1208, 1928]}, 'not a float'),
  ({'type': 1, 'shape': ['batch', 1]}, 'no fixed size'),
])
def test_only_a_few_floats_can_be_fed(info, why):
  got = graph.unfeedable('x', info)
  assert got is None if why is None else why in got


def test_modeld_gives_behavior_cond_its_constant():
  assert graph.modeld_values({'modeld.py': MODELD}, ['behavior_cond']) == {'behavior_cond': {'value': 1.0}}


@pytest.mark.parametrize('code, problem', [
  ("class M:\n  def f(self, inputs):\n    self.npy['behavior_cond'][:] = inputs['behavior_cond']\n", 'only from its inputs'),
  ("class M:\n  def f(self):\n    self.npy['behavior_cond'][:] = 1.0\n  def g(self):\n    self.npy['behavior_cond'][:] = 0.0\n", 'more than one'),
  ("X = 1\n", 'never writes'),
  ("def f(:\n", 'never writes'),
])
def test_modeld_that_gives_no_one_constant_is_a_problem(code, problem):
  assert problem in graph.modeld_values({'modeld.py': code}, ['behavior_cond'])['behavior_cond']['problem']


def test_constants_take_the_forms_modeld_writes():
  code = "import os\nA = -2\nB = int(os.environ.get('B', 3))\nC = np.float32(0.5)\n" + ''.join(
    f"def f{n}(self):\n  self.npy['{n}'][:] = {n}\n" for n in 'ABC')
  assert graph.modeld_values({'m.py': code}, 'ABC') == {'A': {'value': -2.0}, 'B': {'value': 3.0}, 'C': {'value': 0.5}}


def run_with(tmp_path, monkeypatch, io, sources=None, overrides='{}'):
  monkeypatch.setattr(build, 'STATE', tmp_path / 'state.json')
  monkeypatch.setattr(build, 'LIBRARY', tmp_path / 'library')
  monkeypatch.setattr(build, 'OVERRIDES', tmp_path / 'overrides.json')
  (tmp_path / 'overrides.json').write_text(overrides)
  run = build.Run(tmp_path, 0, False)
  run.library[OID] = {'size': 1, 'export': None, 'sources': [], 'tensors': [], 'io': io}
  run.refs['bc'] = {'status': 'resolved', 'oid': OID, 'size': 1, 'method': 'weights', 'names': ['Behavior'],
                    'listing': {'driving_models_chestnut_v29': {'display_name': 'Behavior', 'index': 26}}}
  monkeypatch.setattr(graph, 'modeld_sources', lambda ref: sources if sources is not None else {'modeld.py': MODELD})
  return run


def test_a_model_with_a_value_for_its_extra_input_is_listed_with_it(tmp_path, monkeypatch):
  run = run_with(tmp_path, monkeypatch, BEHAVIOR_IO)
  run.settle_inputs('bc')
  index = run.index()
  assert index['refs']['bc']['inputs'] == {'behavior_cond': 1.0}
  assert [m['ref'] for m in index['models']] == ['bc']
  assert run.reports()[0] == ''


def test_a_model_without_one_is_reported_and_not_listed(tmp_path, monkeypatch):
  run = run_with(tmp_path, monkeypatch, BEHAVIOR_IO, sources={'modeld.py': 'X = 1\n'})
  run.settle_inputs('bc')
  index = run.index()
  assert index['models'] == [] and 'inputs' not in index['refs']['bc']
  assert 'modeld never writes behavior_cond' in run.reports()[0]


def test_an_override_gives_the_value(tmp_path, monkeypatch):
  run = run_with(tmp_path, monkeypatch, BEHAVIOR_IO, sources={'modeld.py': 'X = 1\n'},
                 overrides='{"refs": {"bc": {"inputs": {"behavior_cond": 0.5}}}}')
  run.settle_inputs('bc')
  assert run.index()['refs']['bc']['inputs'] == {'behavior_cond': 0.5}


def test_an_input_that_is_not_a_few_floats_is_reported(tmp_path, monkeypatch):
  io = {**BEHAVIOR_IO, 'inputs': {**BEHAVIOR_IO['inputs'], 'full_frame': {'type': 2, 'shape': [1, 3, 1208, 1928]}}}
  run = run_with(tmp_path, monkeypatch, io)
  run.settle_inputs('bc')
  assert run.index()['models'] == []
  assert 'full_frame is type 2' in run.reports()[0]


def test_a_run_that_cannot_read_modeld_keeps_the_last_answer(tmp_path, monkeypatch):
  run = run_with(tmp_path, monkeypatch, BEHAVIOR_IO)
  run.settle_inputs('bc')
  run.refs['bc'].pop('modeld')

  def down(ref):
    raise build.net.NetworkError('github is down')
  monkeypatch.setattr(graph, 'modeld_sources', down)
  assert not run.guard('inputs', run.settle_inputs, 'bc')
  assert run.refs['bc']['inputs'] == {'behavior_cond': 1.0}


def test_a_model_without_extra_inputs_is_untouched(tmp_path, monkeypatch):
  io = {**BEHAVIOR_IO, 'inputs': {k: v for k, v in BEHAVIOR_IO['inputs'].items() if k != 'behavior_cond'}}
  run = run_with(tmp_path, monkeypatch, io, sources={})
  run.settle_inputs('bc')
  index = run.index()
  assert index['models'] and 'inputs' not in index['refs']['bc']
