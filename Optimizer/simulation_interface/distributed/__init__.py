"""
Distributed Caspar Optimization
================================

Optional add-on that spreads trial simulations across copies of ``Sim_files``
located on different drives (C:, D:, E:, or UNC paths to remote machines).

Components
----------
* ``worker_sim``  - self-contained script that runs ONE trial on a remote drive.
                    Invoked by ``dispatcher`` as a detached subprocess.
* ``dispatcher``  - ``WorkerPool`` that lives in the CWD optimizer process.
                    Tracks per-worker state, dispatches trials round-robin.
* ``poller``      - background thread that scans remote drives for completed
                    result files and feeds them back to the main loop.

Backward compatibility
----------------------
When the optimizer is run WITHOUT a ``worker_dirs.txt`` (or with
``distributed.enabled: 0`` in ``input.txt``), nothing in this package is
imported by the main loop. The existing in-process ``ThreadPoolExecutor``
path runs bit-identically to before.
"""