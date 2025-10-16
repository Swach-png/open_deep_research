import warnings

# Compatibility shim for langgraph_api expecting CONFIG_KEY_STORE on newer langgraph versions
try:
    import langgraph.constants as _lg_public
    # Accessing a missing attribute will raise AttributeError
    getattr(_lg_public, "CONFIG_KEY_STORE")  # type: ignore[attr-defined]
except AttributeError:
    try:
        from langgraph._internal import _constants as _lg_priv
        # Newer langgraph exposes CONFIG_KEY_CACHE instead of CONFIG_KEY_STORE.
        # Provide a backwards-compatible alias for langgraph_api imports.
        setattr(_lg_public, "CONFIG_KEY_STORE", getattr(_lg_priv, "CONFIG_KEY_CACHE"))
        warnings.warn(
            "Applied compatibility alias: CONFIG_KEY_STORE -> CONFIG_KEY_CACHE for langgraph_api.",
            RuntimeWarning,
        )
    except Exception:
        # If anything goes wrong, continue without the alias; import may fail later.
        pass

# Import the app after compatibility adjustments
from langgraph_api.server import app  # noqa: E402


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


