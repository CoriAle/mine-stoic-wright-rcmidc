"""Chain the challenge's own sitecustomize, then (only if STRETCH4_SO101=1) arm the SO-101 hook."""
import importlib.util
import os

_ORIGINAL = '/opt/isaac-compat/sitecustomize.py'
if os.path.exists(_ORIGINAL):
    _spec = importlib.util.spec_from_file_location('_phyrc_sitecustomize', _ORIGINAL)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)

if os.environ.get('STRETCH4_SO101') == '1':
    try:
        from so101_bridge import phyrc_hook
        phyrc_hook.install()
    except Exception as exc:  # never take Isaac down because of the bridge
        print(f'[SO101] hook NOT installed: {exc!r}', flush=True)
