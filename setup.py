from setuptools import setup, find_packages

setup(
    name="labeler-quality",
    version="0.1.0",
    description="Detect biased annotators and measure label quality in crowdsourced tasks",
    author="Your Name",
    url="https://github.com/username/labeler-quality",
    license="Apache-2.0",
    python_requires=">=3.9",
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'numpy==1.24.0',
        'pandas==2.0.0',
        'scikit-learn==1.3.0',
        'scipy==1.11.0',
        'matplotlib==3.7.0',
        'seaborn==0.12.0',
        'click==8.1.0',
        'tqdm==4.66.0',
        'datasets==2.14.0'
    ],
    entry_points={
        'console_scripts': [
            'labeler-quality=labeler_quality.cli:labeler_quality'
        ]
    },
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: Apache Software License'
    ]
)
