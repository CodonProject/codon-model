"""Resolve public re-exports without importing unrelated model families."""

from importlib import import_module


def lazy_exports(namespace, groups, modules=None):
    """Build PEP 562 hooks. Cache only successfully resolved attributes."""
    package = namespace["__name__"]
    sources = {name: source for source, names in groups.items() for name in names}
    modules = dict(modules or {})
    for source in groups:
        if source.startswith(".") and "." not in source[1:]:
            modules.setdefault(source[1:], source)

    def resolve(name):
        if name in sources:
            value = getattr(import_module(sources[name], package), name)
        elif name in modules:
            value = import_module(modules[name], package)
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        namespace[name] = value
        return value

    def listing():
        return sorted(namespace.keys() | sources.keys() | modules.keys())

    return resolve, listing
