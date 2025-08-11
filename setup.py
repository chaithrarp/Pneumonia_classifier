from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="pneumonia-detection",
    version="1.0.0",
    author="Chaithra",
    author_email="rp.chaithtra07@gmail.com",
    description="A deep learning project for pneumonia detection from chest X-ray images",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/chaithrarp/pneumonia-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.19.0",
        "pandas>=1.2.0",
        "tensorflow>=2.8.0",
        "keras>=2.8.0",
        "pillow>=8.0.0",
        "opencv-python>=4.5.0",
        "matplotlib>=3.3.0",
        "seaborn>=0.11.0",
        "scikit-learn>=0.24.0",
        "tqdm>=4.50.0",
        "pyyaml>=5.4.0",
        "pytest>=6.0.0",
        "flask>=2.0.0",
        "streamlit>=1.0.0",
        "albumentations>=1.0.0",
    ],
    extras_require={
        "dev": [
            "black",
            "flake8",
            "isort",
            "mypy",
            "pytest-cov",
            "sphinx",
            "sphinx-rtd-theme",
        ],
        "deploy": [
            "docker",
            "gunicorn",
        ],
    },
    entry_points={
        "console_scripts": [
            "train-model=src.training.trainer:main",
            "evaluate-model=src.evaluation.metrics:main",
            "predict=deployment.app:main",
        ],
    },
    package_data={
        "pneumonia_detection": [
            "config/*.yaml",
            "models/*.h5",
            "data/processed/**/*.jpg",
        ],
    },
    include_package_data=True,
)
