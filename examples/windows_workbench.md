# Optional Windows workbench

Build the release executable and install Pillow and websocket-client >= 1.6
for Python 3.10+ with Tk. Run `python examples/windows_workbench.py`.
Set MDIT_HOME to the executable directory and MDIT_MODELS_DIR to the model
directory if using a nonstandard layout. The Chinese interface is local only.
The bundled web app and native CLI have no Python dependency.

The residency checkbox enables an owned server on loopback. Before loading
a new model the client checks free MiB on GPU 0 via nvidia-smi. Below 9216
or on query failure it requests partitioning. Otherwise it requests DiT
residency, with full residency for FLUX and MOSS from 11520 MiB. These are
heuristics, not capacity guarantees. The release button unloads the slot.
Cancellation can terminate the private process. Changing a prompt or seed
does not reload the recipe. Replacing weights in place requires a manual unload.

External inputs and masks used with the private server are copied into output
as content-addressed mdit-ref-*.ref files for history replay. Treat the whole
directory as private. Deleting these files breaks dependent history records.
Run `python -m unittest discover -s examples` to check the client and UI helpers.
