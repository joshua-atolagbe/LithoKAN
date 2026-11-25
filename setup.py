from setuptools import find_packages, setup

setup(
    name="lithokan",
    version="2.0.0",
    description="LithoKAN: KAN encoder + latent-memory cross-attention for FORCE 2020 lithofacies prediction",
    packages=find_packages(include=["lithokan", "lithokan.*"]),
    install_requires=open("requirements.txt").read().split(),
    python_requires=">=3.10",
)
