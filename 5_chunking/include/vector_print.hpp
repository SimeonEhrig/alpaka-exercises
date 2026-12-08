#pragma once

#include <alpaka/alpaka.hpp>

#include "metadata.hpp"
#include <string>
#include <iomanip>


// Iterate over a data storage object with value type Data. For each data element display the value and the metadata.
// begin_index: index of the first element to print
// max_size: print until the element with the index max_size-1
std::string elemMetaDataToStr(alpaka::concepts::IDataSource<uint32_t> auto& data,
                              alpaka::concepts::IDataSource<ElementMetaData> auto& element_meta_data,
                              uint32_t begin_index,
                              uint32_t max_size)
{
    if (begin_index >= max_size)
    {
        throw std::out_of_range("begin_index needs to be smaller than end_index");
    }


    if (max_size > data.getExtents().product())
    {
        throw std::out_of_range("max_size is bigger than the size of data");
    }

    if (data.getExtents() != element_meta_data.getExtents())
    {
        throw std::out_of_range("data and element_meta_data has not the same extents.");
    }

    std::array names = {
        "index", "value", "loop counter", "local id", "block id", "global id", "chunk id", "chunk elem"
    };

    auto const name_width = std::string(*std::max_element(names.begin(), names.end(), [](auto const& s1, auto const& s2)
    {
        return std::string(s1).length() < std::string(s2).length();
    })).length();

    auto get_data_member = [](uint32_t data_elem, ElementMetaData metadata_elem, uint32_t const data_elem_index,
                              uint32_t const index)
    {
        if (index == 0)
            return data_elem_index;
        if (index == 1)
            return data_elem;
        if (index == 2)
            return metadata_elem.loop_counter;
        if (index == 3)
            return metadata_elem.local_id;
        if (index == 4)
            return metadata_elem.block_id;
        if (index == 5)
            return metadata_elem.global_id;
        if (index == 6)
            return metadata_elem.chunk_index;
        if (index == 7)
            return metadata_elem.chunk_elem;

        throw std::out_of_range(std::string("index ") + std::to_string(index) + " is not implemented");
    };

    std::vector<std::stringstream> ss_streams(names.size());

    for (auto i = 0; i < names.size(); ++i)
    {
        ss_streams[i] << std::setw(name_width) << names[i] << ":";
    }

    using DataType = std::decay_t<decltype(data)>::value_type;
    std::vector<DataType> vec_data(data.getExtents().product());
    for (auto i = 0; i < vec_data.size(); ++i)
    {
        vec_data[i] = data[i];
    }

    auto value_width = std::to_string(*std::max_element(vec_data.begin(), vec_data.end())).length();
    if (std::to_string(max_size).length() > value_width)
    {
        value_width = std::to_string(max_size).length();
    }

    for (auto i = begin_index; i < max_size; ++i)
    {
        auto idx = alpaka::Vec{i};
        for (auto eid = 0; eid < names.size(); ++eid)
        {
            ss_streams[eid] << std::setw(value_width) << get_data_member(data[idx], element_meta_data[idx], i, eid) <<
                " ";
        }
    }

    std::stringstream ss_compiled;
    for (auto const& e : ss_streams)
    {
        ss_compiled << e.str() << "\n";
    }

    return ss_compiled.str();
}
