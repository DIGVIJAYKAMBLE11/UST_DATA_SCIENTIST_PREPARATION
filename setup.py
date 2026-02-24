"""
Setup configuration for the ML Pipeline project.
"""
from setuptools import setup, find_packages
from pathlib import Path

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="ml-pipeline",
    version="1.0.0",
    author="Senior Data Scientist",
    description="End-to-end ML pipeline covering classical ML, CNN, RNN, and Transformers",
    long_description=long_description,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "fastapi>=0.103.0",
        "pyyaml>=6.0.1",
        "loguru>=0.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.9.0",
            "flake8>=6.1.0",
            "mypy>=1.5.0",
        ],
        "dl": [
            "torch>=2.0.0",
            "torchvision>=0.15.0",
            "tensorflow>=2.13.0",
            "transformers>=4.35.0",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    entry_points={
        "console_scripts": [
            "train=pipeline.training_pipeline:main",
            "predict=pipeline.inference_pipeline:main",
        ]
    },
)
