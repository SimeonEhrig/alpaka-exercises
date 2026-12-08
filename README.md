# alpaka exercises

The repository contains several exercises that can be completed independently of one another. Each folder contains a `README.md` file with the corresponding task. In most cases, there are gaps in the source code that need to be filled in. The gaps are marked with `TODO:`. Replace the `TODO:` comments with source code so that the examples can be compiled and run.

Each folder also contains a `solution` folder with the solution. We strongly recommend that you complete the exercises in order.

# Requirements

The tasks requires:
- CMake 3.25 or newer
- GCC 12-16 or Clang 17 - 23
- CUDA 12.5 - 13.4

Every time a task is build, `alpaka` is automatically downloaded.

# Building

Unless otherwise specified in the specific task, the standard commands to build a task are as follows:

```bash
# or another task folder
cd 0_compile_and_run
mkdir build && cd build
cmake ..
# this step normally fails because the source has gaps
cmake --build . -j
./alpaka_task
```
