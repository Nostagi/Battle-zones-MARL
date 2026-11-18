"""pip install ./battle_zones   (or pip install git+https://.../battle_zones)

The patched MAgent2 engine (battle_zones/csrc) is compiled with g++ at install
time; if that fails it is compiled lazily on first import.
"""
import os

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py


class BuildWithEngine(build_py):
    def run(self):
        super().run()
        try:
            import importlib.util

            src = os.path.join(self.build_lib, "battle_zones", "engine.py")
            spec = importlib.util.spec_from_file_location("_bz_engine", src)
            engine = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(engine)

            out = os.path.join(self.build_lib, "battle_zones", "libmagent_zones.so")
            engine.build(out, verbose=True)
        except Exception as e:  # pragma: no cover
            print(f"[battle_zones] engine pre-build skipped ({e}); it will be built on import")


setup(
    name="battle_zones",
    version="1.0.0",
    description="MAgent2 battle with HP-regeneration zones (easy / hard settings)",
    packages=find_packages(),
    package_data={"battle_zones": ["csrc/*", "csrc/*/*", "libmagent_zones.so*"]},
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=["magent2==0.3.4", "pettingzoo>=1.23", "gymnasium", "numpy>=1.21"],
    cmdclass={"build_py": BuildWithEngine},
)
