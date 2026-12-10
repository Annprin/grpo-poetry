from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/GRPO_poetry_improved.ipynb"
    nb = nbformat.read(path, as_version=4)
    km = KernelManager(kernel_name="python3")
    bootstrap = ("import os,sys; "
                 "sys.path[:] = [p for p in sys.path if not "
                 "(os.environ.get('MMOT_ISOLATE_IMPORTS') == '1' and p.startswith(('/data/', '/home/admin/projects/')))]; "
                 "from ipykernel.kernelapp import IPKernelApp; IPKernelApp.launch_instance()")
    km.kernel_spec.argv = [sys.executable, "-c", bootstrap, "-f", "{connection_file}"]
    try:
        NotebookClient(nb, km=km, timeout=600, resources={"metadata": {"path": str(root)}}).execute()
    finally:
        if km.has_kernel:
            km.shutdown_kernel(now=True)
    nbformat.write(nb, path)
    print("Ноутбук выполнен:", path)
