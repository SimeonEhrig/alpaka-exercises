#pragma once

#include <type_traits>

#include <alpaka/alpaka.hpp>

#include <matplot/matplot.h>

void drawGraphPNG(alpaka::concepts::IDataSource auto data)
{
    static_assert(data.dim() == 1);

    std::vector<uint32_t> y(data.getExtents()[0]);

    for (auto i = 0; i < data.getExtents()[0]; ++i)
    {
        y[i] = data[i].value;
    }
    matplot::stairs(y, "blue");

    matplot::save("graph", "png");
}
