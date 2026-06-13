"""
operon_pdk.autograd — minimal reverse-mode automatic differentiation.

Pure stdlib (only `math`). No numpy, no torch. This exists so the PDK's
physics graph is *differentiable end to end*: a single forward pass evaluates
the design -> failure chain, and a single backward pass returns d(failure)/d(input)
for every input. That gradient is exactly the "back-and-forth propagation" the
diagnostic engine uses to localise a fault.

Design notes
------------
- One scalar node type, `Value`. A physics quantity that should be traced is a
  Value; a fixed physical constant can stay a plain float.
- `Value.backward()` runs reverse-mode autodiff over the whole DAG built since
  the leaves were created.
- This is the v0.1 substitute for a trained NN. The interfaces (forward eval +
  per-input sensitivity) match what the v0.2 graph-attention "neural marker"
  will expose, so the diagnostic engine on top does not change when surrogates
  land. See docs/operon_pnn_architecture_v0.1.md sec 3.5.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable


class Value:
    """A differentiable scalar in the physics computation graph."""

    __slots__ = ("data", "grad", "_backward", "_prev", "label")

    def __init__(self, data, _children=(), label: str = ""):
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev = set(_children)
        self.label = label

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _wrap(x) -> "Value":
        return x if isinstance(x, Value) else Value(x)

    def __repr__(self) -> str:
        tag = f" '{self.label}'" if self.label else ""
        return f"Value({self.data:.6g}{tag}, grad={self.grad:.6g})"

    # ---- arithmetic ----------------------------------------------------
    def __add__(self, other) -> "Value":
        other = self._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other) -> "Value":
        other = self._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other) -> "Value":
        # supports Value ** (float|int|Value)
        other = self._wrap(other)
        base = self.data
        expo = other.data
        out = Value(base ** expo, (self, other), f"**")

        def _backward():
            # d/dself: expo * base**(expo-1)
            if base != 0.0 or expo >= 1.0:
                self.grad += (expo * base ** (expo - 1.0)) * out.grad
            # d/dexpo: base**expo * ln(base)  (only if base > 0)
            if base > 0.0:
                other.grad += (base ** expo) * math.log(base) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other) -> "Value":
        return self * self._wrap(other) ** -1.0

    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other) -> "Value":
        return self + (-self._wrap(other))

    # reflected ops so `2 * v`, `1 - v`, `3 / v` work
    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return self._wrap(other) + (-self)

    def __rtruediv__(self, other):
        return self._wrap(other) * self ** -1.0

    def __rpow__(self, other):
        return self._wrap(other) ** self

    # ---- transcendental ------------------------------------------------
    def exp(self) -> "Value":
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> "Value":
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def sqrt(self) -> "Value":
        return self ** 0.5

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def abs(self) -> "Value":
        out = Value(abs(self.data), (self,), "abs")

        def _backward():
            self.grad += (1.0 if self.data >= 0 else -1.0) * out.grad

        out._backward = _backward
        return out

    # ---- autodiff driver ----------------------------------------------
    def backward(self) -> None:
        """Reverse-mode pass. Populates `.grad` on every node feeding this one."""
        topo: list[Value] = []
        visited: set[Value] = set()

        def build(v: "Value"):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        for v in topo:
            v.grad = 0.0
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


# ---- module-level convenience so callers can write ag.exp(x) -----------
def exp(x):
    return x.exp() if isinstance(x, Value) else math.exp(x)


def log(x):
    return x.log() if isinstance(x, Value) else math.log(x)


def sqrt(x):
    return x.sqrt() if isinstance(x, Value) else math.sqrt(x)


def value(x, label: str = "") -> Value:
    """Promote a float to a traced leaf Value."""
    v = Value(x)
    v.label = label
    return v


def zero_grads(values: Iterable[Value]) -> None:
    for v in values:
        v.grad = 0.0
