#pragma once

#include <limits>
#include <cstdint>
#include <random>

#include <alpaka/alpaka.hpp>

void rand_init_dataStorage(alpaka::concepts::IView<uint32_t> auto data, uint32_t const seed) requires requires
{
    alpaka::getApi(data) == alpaka::api::host;
}
{
    if (data.getExtents().product() > (std::numeric_limits<uint32_t>::max() / 9))
    {
        throw std::out_of_range(
            "data has more than 477218588 elements. If all elements are set to 9 and summarized, there will be an integer overflow.");
    }

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> distribution{0, 9};

    for (alpaka::concepts::Vector auto  idx : alpaka::IdxRange(data.getExtents()))
    {
        data[idx] = distribution(rng);
    }
}
