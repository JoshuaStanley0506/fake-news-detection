"""Service layer: everything the pages need that is not presentation.

``backend`` selects the ML backend adapter (real ``src`` package or the
clearly marked development mock). ``datasets`` and ``history`` handle
frontend-owned local persistence.
"""
