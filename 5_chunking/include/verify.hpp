#pragma once

#include <alpaka/alpaka.hpp>

bool verify(alpaka::concepts::IDataSource<uint32_t> auto data, uint32_t const chunk_size)
{
    for (uint32_t chunk_counter = 0; uint32_t const elem : data)
    {
        if (elem != chunk_counter)
        {
            return false;
        }
        chunk_counter = (chunk_counter + 1) % chunk_size;
    }
    return true;
}
