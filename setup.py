from setuptools import setup, find_packages

setup(
    name="litho_kan",
    version="0.1.0",
    description="MLP / KAN / Attention-KAN (LithoKAN) comparison for FORCE 2020 lithofacies prediction",
    packages=find_packages(include=["litho_kan", "litho_kan.*"]),
    install_requires=[
        "torch>=2.0",
        "numpy>=1.23",
        "pandas>=1.5",
        "scikit-learn>=1.2",
        "imbalanced-learn>=0.11",
        "scipy>=1.9",
        "matplotlib>=3.6",
        "seaborn>=0.12",
    ],
    python_requires=">=3.9",
)
