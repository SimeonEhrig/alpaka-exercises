# Reduce

This assignment implements a reduction kernel that uses chunking and shared memory to speed up execution.

- **Task 1:** Implement a chunk-based reduction. Each chunk must add its partial sum to the total sum `out`. The size of `in` is a multiple of `chunk_size`.
- **Task 2:** Extend the kernel from Task 1 to reduce an input of arbitrary size. Therefore, the last chunk may not contain `chunk_size` elements.

Take a look at the code in the lecture slides. The reduction is already performed chunk-wise there. You need to extent it to iterate over all chunks.

# Parallel reduction of a Chunk

The chunk must be a size that is a power of 2. The algorithm takes the chunk and halves its size. The second half is added to the first half. This is repeated until the elements 0 and 1 are combined. In the end, element 0 contains the sum of the block.

![reduction scheme](docs/reduction.svg)

# Performance Note 
The solution to Exercise 2 is generally not used in the production environment. It is intended for educational purposes. The additional checks in the kernel result in significant performance losses. Instead, a different solution is used. If the size does not match a multiple of `chunk_size`, the n-1 chunks are processed using the kernel from Task 1, and the last chunk is summarized separately and added to the total.
