"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink-model-index and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

What a model takes beyond what jetlink feeds it, and what comma feeds that.

jetlink feeds a graph its frame, its state or history queues and three
scalars (desire, traffic_convention, action_t). comma's behavior-conditioned
models (December 2026) take one input more, behavior_cond (1, 1), which
comma's modeld sets to 1.0. jetlink sends such an extra input the value
comma's modeld gives it at the model's commit, and this module finds both
halves:

- `graph_io` reads an ONNX's inputs and outputs from its last few MB. A
  GraphProto ends with its inputs, outputs and value_info, after hundreds of MB
  of initializers, so no ONNX is downloaded whole for this.
- `modeld_values` reads comma's modeld sources at a commit for the constants it
  writes into an input (`self.npy['behavior_cond'][:] = BEHAVIOR_COND`, and
  `BEHAVIOR_COND = float(os.getenv('BEHAVIOR_COND', '1.0'))`). It reads the
  code as Python, never runs it, and gives up on anything that is not one
  plain constant.
"""
from __future__ import annotations

import ast

from model_index import lfs, net

# What jetlink consumes itself, by layout: jetlink/spec.py STATEFUL_INPUTS and
# QUEUED_INPUTS. A stateful graph also takes each state_<q> it returns as next_state_<q>.
STATEFUL_INPUTS = frozenset({'new_img', 'desire', 'traffic_convention', 'action_t'})
QUEUED_INPUTS = frozenset({'img', 'big_img', 'features_buffer', 'desire_pulse', 'traffic_convention', 'action_t'})
# jetlink/spec.py MAX_EXTRA_ELEMENTS: an extra input is a few floats a frame
MAX_EXTRA_ELEMENTS = 64
# ONNX TensorProto element types an extra input may have
FLOAT_TYPES = {1: 'float32', 10: 'float16'}

TAIL = 4 << 20
TAIL_MAX = 64 << 20
# the chain must start this far into the window, or the window may have cut
# into the inputs: it is doubled then
MARGIN = 64 << 10

_GRAPH_TAIL_FIELDS = {11, 12, 13, 14, 15, 16}   # input, output, value_info, ..., metadata_props
_MODEL_TAIL_FIELDS = {8, 9, 10, 14, 20, 25}     # opset_import, ..., metadata_props, training_info, functions


def _varint(b, i: int) -> tuple[int, int]:
  result = shift = 0
  while True:
    c = b[i]
    i += 1
    result |= (c & 0x7f) << shift
    shift += 7
    if c < 0x80:
      return result, i


def _field(b, i: int) -> tuple[int, int, int | None, tuple[int, int] | None, int]:
  """(field, wire, varint or None, (start, end) or None, next)."""
  key, i = _varint(b, i)
  number, wire = key >> 3, key & 7
  if wire == 0:
    value, i = _varint(b, i)
    return number, wire, value, None, i
  if wire == 2:
    n, i = _varint(b, i)
    if i + n > len(b):
      raise ValueError('field runs past the end')
    return number, wire, None, (i, i + n), i + n
  if wire == 1:
    return number, wire, None, None, i + 8
  if wire == 5:
    return number, wire, None, None, i + 4
  raise ValueError(f'wire type {wire}')


def _fields(b, start: int, end: int):
  i = start
  while i < end:
    number, wire, value, span, i = _field(b, i)
    yield number, wire, value, span
  if i != end:
    raise ValueError('message runs past its end')


def _value_info(b, start: int, end: int) -> tuple[str, int | None, list[int | str]]:
  """ValueInfoProto: (name, element type, shape) with a dim_param as its name."""
  name, elem, dims = None, None, []
  for number, _, _, span in _fields(b, start, end):
    if number == 1 and span:
      name = bytes(b[span[0]:span[1]]).decode()
    elif number == 2 and span:   # TypeProto
      for tn, _, _, tspan in _fields(b, *span):
        if tn != 1 or not tspan:  # tensor_type
          continue
        for fn, _, fv, fspan in _fields(b, *tspan):
          if fn == 1 and fv is not None:
            elem = fv
          elif fn == 2 and fspan:  # TensorShapeProto
            for dn, _, _, dspan in _fields(b, *fspan):
              if dn != 1 or not dspan:
                continue
              dim: int | str = '?'
              for vn, _, vv, vspan in _fields(b, *dspan):
                if vn == 1 and vv is not None:
                  dim = vv
                elif vn == 2 and vspan:
                  dim = bytes(b[vspan[0]:vspan[1]]).decode()
              dims.append(dim)
  if not name:
    raise ValueError('a value without a name')
  return name, elem, dims


def _chain(b, start: int) -> dict | None:
  """The graph's tail read from `start`: inputs and outputs up to the graph's
  end, then nothing but ModelProto fields to the end of the file."""
  inputs, outputs, i = {}, [], start
  while i < len(b):
    number, wire, _, span, i = _field(b, i)
    if number not in _GRAPH_TAIL_FIELDS or wire != 2:
      return None
    if number == 11:
      name, elem, dims = _value_info(b, *span)
      inputs[name] = {'type': elem, 'shape': dims}
    elif number == 12:
      outputs.append(_value_info(b, *span)[0])
    if outputs and _model_tail(b, i):
      return {'inputs': inputs, 'outputs': outputs}
  return None


def _model_tail(b, i: int) -> bool:
  try:
    while i < len(b):
      number, _, _, _, i = _field(b, i)
      if number not in _MODEL_TAIL_FIELDS:
        return False
    return i == len(b)
  except (ValueError, IndexError):
    return False


def parse_tail(b) -> tuple[int, dict] | None:
  """(where the inputs start, {inputs, outputs}) from the last bytes of an
  ONNX, or None. The first field-11 record from which the whole rest of the
  window parses as the graph's tail and then the model's is the graph's first
  input: a false start inside initializer bytes would have to parse as
  protobuf all the way to the end of the file."""
  view = memoryview(b)
  i = 0
  while (i := b.find(b'\x5a', i)) != -1:
    try:
      if found := _chain(view, i):
        return i, found
    except (ValueError, IndexError, UnicodeDecodeError):
      pass
    i += 1
  return None


def graph_io(oid: str, size: int) -> dict:
  """{inputs: {name: {type, shape}}, outputs: [names]} of the ONNX `oid`,
  from range requests for its tail. Raises net.NetworkError when no window up
  to TAIL_MAX holds the whole input list."""
  pointer = lfs.Pointer(oid, size)
  n = TAIL
  while True:
    n = min(n, size)
    body = lfs.tail(pointer, n)
    found = parse_tail(body)
    if found is not None and (found[0] >= MARGIN or n == size):
      return found[1]
    if n >= min(size, TAIL_MAX):
      raise net.NetworkError(f'{oid[:16]}: no graph inputs in its last {n >> 20} MB')
    n *= 2


def extra_inputs(io: dict) -> dict[str, dict]:
  """The inputs jetlink does not feed itself (jetlink/spec.py extra_input_names)."""
  inputs, outputs = io['inputs'], set(io['outputs'])
  if 'new_img' in inputs:
    consumed = STATEFUL_INPUTS | {n for n in inputs if f'next_{n}' in outputs}
  else:
    consumed = QUEUED_INPUTS
  return {n: v for n, v in sorted(inputs.items()) if n not in consumed}


def unfeedable(name: str, info: dict) -> str | None:
  """Why jetlink cannot send an extra input as floats, or None."""
  if info.get('type') not in FLOAT_TYPES:
    return f'{name} is type {info.get("type")}, not a float'
  count = 1
  for d in info.get('shape', []):
    if not isinstance(d, int):
      return f'{name} has a dimension {d!r} of no fixed size'
    count *= d
  return f'{name} has {count} values, more than {MAX_EXTRA_ELEMENTS}' if count > MAX_EXTRA_ELEMENTS else None


# --- comma's modeld -----------------------------------------------------------------

MODELD_DIRS = tuple(d.rsplit('/', 1)[0] for d in lfs.MODEL_DIRS)


def modeld_sources(ref: str) -> dict[str, str]:
  """Every .py in comma's modeld directory at `ref`: path -> text."""
  for d in MODELD_DIRS:
    try:
      listing = net.github(f'repos/commaai/openpilot/contents/{d}?ref={ref}')
    except net.NotFound:
      continue
    return {f'{d}/{e["name"]}': net.get(lfs.RAW_URL.format(ref=ref, path=f'{d}/{e["name"]}')).decode()
            for e in listing if isinstance(e, dict) and e.get('type') == 'file' and e.get('name', '').endswith('.py')}
  raise net.NotFound(f'{ref[:10]}: no modeld directory')


def _number(text) -> float | None:
  try:
    value = float(text)
  except (TypeError, ValueError):
    return None
  return value if value == value and abs(value) != float('inf') else None


def _constant(node, names: dict[str, float]) -> float | None:
  """A plain number an expression always is: a literal, a module constant,
  float()/int()/np.float32() of one, or os.getenv/os.environ.get's default."""
  if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
    return _number(node.value) if isinstance(node.value, (int, float, str)) else None
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
    inner = _constant(node.operand, names)
    return -inner if inner is not None else None
  if isinstance(node, ast.Name):
    return names.get(node.id)
  if isinstance(node, ast.Call) and not node.keywords:
    func = ast.unparse(node.func)
    if func in ('float', 'int', 'np.float32', 'np.float16', 'numpy.float32') and len(node.args) == 1:
      return _constant(node.args[0], names)
    if func in ('os.getenv', 'os.environ.get', 'getenv') and len(node.args) == 2:
      return _constant(node.args[1], names)
  return None


def _npy_target(node) -> str | None:
  """`self.npy['name'][:]` (or `self.npy['name']`): the input written."""
  if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and isinstance(node.value, ast.Subscript):
    node = node.value
  if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == 'npy'
          and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
    return node.slice.value
  return None


def modeld_values(sources: dict[str, str], wanted) -> dict[str, dict]:
  """For each input in `wanted`: {'value': x} when comma's modeld writes it
  one constant x and nothing else that is a constant, {'dynamic': True} when it
  writes it only what changes (modeld's inputs), and {'problem': why} otherwise."""
  found: dict[str, dict] = {n: {'constants': set(), 'dynamic': False} for n in wanted}
  for text in sources.values():
    try:
      tree = ast.parse(text)
    except SyntaxError:
      continue
    names: dict[str, float] = {}
    for node in tree.body:
      if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if (v := _constant(node.value, names)) is not None:
          names[node.targets[0].id] = v
    for node in ast.walk(tree):
      if not isinstance(node, ast.Assign):
        continue
      for target in node.targets:
        if (name := _npy_target(target)) in found:
          value = _constant(node.value, names)
          if value is None:
            found[name]['dynamic'] = True
          else:
            found[name]['constants'].add(value)
  out = {}
  for name, f in found.items():
    if len(f['constants']) == 1:
      out[name] = {'value': next(iter(f['constants']))}
    elif f['constants']:
      out[name] = {'problem': f'modeld writes {name} more than one constant ({", ".join(map(str, sorted(f["constants"])))})'}
    elif f['dynamic']:
      out[name] = {'problem': f'modeld writes {name} only from its inputs, never a constant'}
    else:
      out[name] = {'problem': f'modeld never writes {name}'}
  return out
