from setuptools import setup
import setuptools

setup(name='wbfm',
      version='1.4.0',
      description='Whole Brain Freely Moving neuron tracking and analysis',
      url='https://github.com/Zimmer-lab/wbfm',
      author='Charles Fieseler',
      author_email='charles.fieseler@gmail.com',
      license='MIT',
      packages=setuptools.find_namespace_packages(),
      zip_safe=False,
    include_package_data=True,
      package_data={
            # Everything that is needed to create and run projects, e.g. pipeline.smk, RUNME.sh and the cluster scripts
            # README.md: some folders of new_project_defaults contain nothing else
            "wbfm": ["**/*.yaml", "**/*.smk", "**/*.sh", "**/*.sbatch", "**/README*.md", "nn_checkpoints/*.npy",
                     "new_project_defaults/.cache/*"],
            "wbfm.utils.tracklets": ["ppca-LICENSE.txt"],
      },
      )
