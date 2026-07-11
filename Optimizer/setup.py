from setuptools import setup, find_packages

setup(
    name="opti_base",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "PyYAML",
        "ax-platform",
        "botorch",
        "pandas",
        "matplotlib",
        "numpy"
    ],
)
