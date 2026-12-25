import subprocess
import sys


def test_importing_categorical_api_does_not_import_torch():
    code = (
        "import sys\n"
        "import aice\n"
        "from aice import CategoricalAgent, load_model, tmaze_model\n"
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if m.startswith('torch'))\n"
        "agent = CategoricalAgent(tmaze_model(), horizon=1)\n"
        "agent.step(0)\n"
        "assert 'torch' not in sys.modules\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
