# Explicit Host Accelerator Memory

The code allocates memory on the GPU for 20 elements and initializes it with values from 0 to 19. A transformation function is then applied to the memory, increasing each value by 1. The output buffer should contain values from 1 to 20. The code uses separate memory for the host and the accelerator, therefore explicit memory copies are required.
