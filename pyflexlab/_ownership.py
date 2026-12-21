"""Process-local arbitration. No AI imports, services or VISA discovery on import."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from inspect import isfunction, signature
from threading import Lock, local

from pyvisa.rname import to_canonical_name, InvalidResourceName


class InstrumentBusy(RuntimeError):
    """An instrument is in use. Do not reset it or clean up another run."""


_lock = Lock()
_active = Counter()
_claims = {}
_counts = Counter()
_worker = local()


def _address(value):
    try:
        return to_canonical_name(value).upper()
    except InvalidResourceName:
        # A VISA alias is opaque without opening a resource manager.
        return value.upper()


def _keys(instruments, addresses=()):
    keys = set()
    for obj in instruments:
        # A shutdown target can also be a bound method of a handed-off meter.
        obj = getattr(obj, "__self__", obj)
        keys.add(id(obj))
        attrs = getattr(obj, "__dict__", {})
        address = attrs.get("_pylab_resource")
        if address:
            keys.add(address)
        keys.update(attrs.get("_pylab_addresses", ()))
        # Lock-in AUX wrappers and B2902B channels share a physical driver.
        for name in ("meter", "meter_all"):
            if attrs.get(name) is not None:
                keys.add(id(attrs[name]))
    keys.update(_address(a) for a in addresses if isinstance(a, str))
    return keys


@contextmanager
def using(instruments, addresses=()):
    keys = _keys(instruments, addresses)
    with _lock:
        if any(k in _claims and _claims[k] is not getattr(_worker, "owner", None)
               for k in keys):
            raise InstrumentBusy("AI owns this instrument. Stop and reclaim the session first.")
        _active.update(keys)
    try:
        yield
    finally:
        with _lock:
            for key in keys:
                _active[key] -= 1
                if not _active[key]:
                    del _active[key]


@contextmanager
def exclusive(instrument, *, group=None):
    """Held by the single instrument worker, including between rounds."""
    keys = _keys([instrument])
    owner = group if group is not None else object()
    with _lock:
        if any(k in _active or (k in _claims and _claims[k] is not owner) for k in keys):
            raise InstrumentBusy("Instrument already in use")
        _claims.update(dict.fromkeys(keys, owner))
        _counts.update(keys)
    _worker.owner = owner
    try:
        yield
    finally:
        del _worker.owner
        with _lock:
            for key in keys:
                _counts[key] -= 1
                if not _counts[key]:
                    del _claims[key], _counts[key]


def _guard(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with using((self,)):
            return method(self, *args, **kwargs)
    return call


def guarded_meter(cls):
    """Protect public operations including inherited ramps and property access."""
    init = cls.__init__
    default = signature(init).parameters.get("GPIB")

    @wraps(init)
    def construct(self, *args, **kwargs):
        if default is not None:
            # Meter.__del__ also runs if construction is refused before __init__.
            self.meter = None
            address = args[0] if args else kwargs.get("GPIB", default.default)
            if isinstance(address, str):
                self._pylab_resource = _address(address)
        elif addresses:
            bound = signature(init).bind(self, *args, **kwargs)
            bound.apply_defaults()
            self._pylab_addresses = tuple(_address(bound.arguments[n]) for n in addresses)
        with using((self,)):
            init(self, *args, **kwargs)

    addresses = [n for n in ("address", "address_up", "address_down")
                 if n in signature(init).parameters]
    cls.__init__ = construct
    for name in dir(cls):
        if name.startswith("_"):
            continue
        member = next(base.__dict__[name] for base in cls.__mro__ if name in base.__dict__)
        if isfunction(member):
            setattr(cls, name, _guard(member))
        elif isinstance(member, property):
            setattr(cls, name, property(*(_guard(fn) if fn else None
                                          for fn in (member.fget, member.fset, member.fdel)),
                                         doc=member.__doc__))
    return cls


def guard_recipe(method):
    @wraps(method)
    def call(self, recipe):
        with using([*(recipe.wrapper_lst or ()), *recipe.shutdown]):
            return method(self, recipe)
    return call


def guard_load(method):
    @wraps(method)
    def call(self, meter_no, *address, **kwargs):
        with using((), address):
            return method(self, meter_no, *address, **kwargs)
    return call


def guard_inputs(method):
    params = signature(method)

    @wraps(method)
    def call(*args, **kwargs):
        instruments = params.bind(*args, **kwargs).arguments.get("wrapper_lst")
        with using(instruments or ()):
            return method(*args, **kwargs)
    return call
