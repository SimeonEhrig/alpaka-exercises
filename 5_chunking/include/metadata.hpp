#pragma once

struct ElementMetaData
{
    uint32_t local_id;
    uint32_t block_id;
    uint32_t global_id;
    uint32_t chunk_index;
    uint32_t chunk_elem;
    uint32_t loop_counter;
};

struct GeneralMetaData
{
    uint32_t num_blocks;
    uint32_t block_size;
};
