# Chunking

The task demonstrate chunking of data to use shared memory. Therefore, it requires working with global and local threads. The application has two configuration parameters: `data_size` and `frame_size`. The `data_size` parameter specifies the total number of output values, while `frame_size` defines the size of a chunk. If the application is working correctly, it repeatedly writes the numbers from 0 to `frame_size` to the output. For example:

```
data_size=10
frame_size=3

[ 0 1 2 0 1 2 0 1 2 0 ]

data_size=14
frame_size=4

[ 0 1 2 3 0 1 2 3 0 1 2 3 0 1 ]
```

The kernel performs two steps:
1. It writes the numbers for a single chunk to the shared memory.
2. It repeatedly reads from the shared memory and writes the chunk numbers to the output.

## Naming

In the source code, you will find the terms chunk extents, chunk index and chunk element index.

- chunk extents: 1D size of a chunk (similar to the block size)
- chunk index: index of a chunk (similar to the block index)
- chunk element index: index inside a chunk (similar to the thread index)

![chunk name](./docs/chunk_naming.svg)

# FrameSpec, ThreadSpec and Chunks

The `FrameSpec` is used to optimize the level of parallelism. Depending on the device used (CPU or GPU), different numbers of frames and frame sizes can result in an increase or decrease in a kernel’s performance. Sometimes a device does not have enough hardware resources to assign a separate execution unit to every frame and every frame element. To ensure that the kernel can still run on a device that lacks sufficient hardware resources, the `FrameSpec` is lower into the `ThreadSpec`, which describes the degree of parallelism for a specific kernel on a specific device.

The `FrameSpec` defines the maximum size of a `ThreadSpec`. If the actual device has enough resources, the number of blocks in the `ThreadSpec` equals the number of frames in the `FrameSpec`, and the number of threads equals the number of frames.

The following example shows how the same `FrameSpec` results in different `ThreadSpecs`. We use the `FrameSpec{20, 32}` (20 frames, frame size 32).
- We are using a GPU with 25 cores, each of which has 32 threads: The `ThreadSpec` is `{20,32}`.
- We are using a CPU with 16 cores, each of which can execute one thread: The `ThreadSpec` is `{16,1}`.

A `Chunk` is a user-defined element. In this exercise, we use the `FrameSpec` to specify the size and number of chunks. Therefore, the number of chunks and the chunk size are constant and device-independent. It is not necessary to use the `FrameSpec` to define chunk properties, but for this task, it is a good approach. This relationship also means that, if the device has sufficient hardware resources, each execution unit processes a single chunk element. If this is not the case, an execution unit must process more than one chunk element.
