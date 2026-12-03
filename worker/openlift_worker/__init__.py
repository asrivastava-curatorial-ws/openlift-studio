"""OpenLift Studio worker.

The worker is a small local HTTP service (FastAPI) that owns everything the
desktop UI cannot do by itself: it creates one isolated Python environment per
backend (gsplat, TRELLIS.2, TripoSplat, iw3, 4DGaussians, cadrille, ...),
downloads model weights once into a shared cache, and runs pipeline jobs as
subprocesses inside those environments.

Upstream projects are never modified: they are cloned at pinned commits or
installed as pinned packages, and driven through the small adapter scripts in
``adapters/``.
"""

__version__ = "1.1.4"
APP_NAME = "OpenLift Studio"
APP_ID = "openlift-studio"
