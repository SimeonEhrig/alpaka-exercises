#pragma once

#include <alpaka/alpaka.hpp>

#include <string>
#include <utility>
#include <cmath>
#include <iomanip>

#include "helper.hpp"

// return a list of element indices where the next element of a element is bigger or smaller than 1
template <alpaka::concepts::IDataSource TDataSource, typename TIdx = TDataSource::index_type>
std::vector<TIdx> getIndexBreaks(TDataSource& data)
{
    std::vector<TIdx> indices;
    for (TIdx i = 0; i < data.getExtents()[0] - 1; ++i)
    {
        if (std::abs(data[i] - data[i + 1]) > 1)
        {
            indices.push_back(i);
        }
    }

    return indices;
}

// render data to string
// only display the elements which are defined in indices_breaks and 2 elements before and after
// return also for each position in indices_breaks the relative difference in number of characters to it's prevision
// position
//  for the first element, return the distance the index break and the beginning of the line
template <alpaka::concepts::IDataSource TDataSource, typename TIdx = TDataSource::index_type>
std::pair<std::string, std::vector<TIdx>> renderVector(TDataSource& data, std::vector<TIdx> indices_breaks)
{
    std::vector<TIdx> local_rendered_indices_pos{};
    std::vector<TIdx> global_rendered_indices_pos{};
    std::stringstream ss;
    std::string prefix{"["};

    TIdx render_index_offset = 0;
    for (TIdx i = 0; i < indices_breaks.size(); ++i)
    {
        TIdx index_break = indices_breaks[i];
        std::stringstream local_ss{};

        if (i == 0)
        {
            local_ss << prefix;
            if (index_break > 2)
            {
                local_ss << ".., " << data[index_break - 2] << ", " << data[index_break - 1] << ", ";
            }
            else
            {
                for (TIdx j = 0; j < index_break; ++j)
                {
                    local_ss << data[j] << ", ";
                }
            }
            TIdx cursor_pos = render_index_offset + local_ss.str().size() + 1;
            global_rendered_indices_pos.push_back(cursor_pos);
            local_rendered_indices_pos.push_back(cursor_pos);

            local_ss << data[index_break] << ", ";

            render_index_offset = local_ss.str().size() - cursor_pos;
            ss << local_ss.str();
            continue;
        }

        TIdx index_break_before = indices_breaks[i - 1];
        TIdx index_diff = index_break - index_break_before;
        if (index_diff > 4)
        {
            ss << data[index_break_before + 1] << ", " << data[index_break_before + 2] << ", " << ".., "
                << data[index_break - 2] << ", " << data[index_break - 1] << ", ";
        }
        else
        {
            for (TIdx j = index_diff; j > 0; --j)
            {
                if ((index_break - j) > index_break_before)
                {
                    ss << data[index_break - j] << ", ";
                }
            }
        }
        local_rendered_indices_pos.push_back(ss.str().size() - global_rendered_indices_pos.back() + 1);
        global_rendered_indices_pos.push_back(ss.str().size() + 1);
        ss << data[index_break] << ", ";
    }

    TIdx last_index_break = indices_breaks.back();
    TIdx last_index = data.getExtents()[0] - 1;
    TIdx missing_elements = last_index - last_index_break;

    if (missing_elements > 4)
    {
        ss << data[last_index_break + 1] << ", " << data[last_index_break + 2] << ", " << ".., "
            << data[last_index - 1] << ", ";
    }
    else
    {
        for (TIdx j = last_index_break + 1; j < last_index; ++j)
        {
            ss << data[j] << ", ";
        }
    }

    ss << data[last_index] << "]";

    return {ss.str(), local_rendered_indices_pos};
}

// return rendered element positions
std::string renderIndexPos(auto rendered_indices_pos, auto indices_breaks)
{
    std::stringstream ss;

    typename decltype(indices_breaks)::size_type offset = 0;
    for (auto i = 0; i < indices_breaks.size(); ++i)
    {
        std::string index = std::to_string(indices_breaks[i]);
        ss << std::string(rendered_indices_pos[i] - 1 - offset, ' ') << indices_breaks[i];
        offset = index.size() - 1;
    }
    ss << "\n";

    for (auto e : rendered_indices_pos)
    {
        ss << std::string(e - 1, ' ') << "|";
    }
    ss << "\n";
    for (auto e : rendered_indices_pos)
    {
        ss << std::string(e - 1, ' ') << "V";
    }
    return ss.str();
}

// display elements of data source, if the difference between a element and it's successor is bigger than 1
// also display the index position of this element
std::string dataSourceToStrSparse(alpaka::concepts::IDataSource auto& data)
{
    static_assert(data.dim() == 1);
    auto indices_breaks = getIndexBreaks(data);

    if (indices_breaks.size() == 0)
    {
        auto size = data.getExtents().product();
        if (size <= 100)
        {
            return dataSourceToStr(data);
        }
        else
        {
            std::stringstream ss;
            ss << "[ " << data[0] << ", " << data[1] << ", " << data[2] << " ... ";
            ss << data[size - 3] << ", " << data[size - 2] << ", " << data[size - 1] << " ]";
            return ss.str();
        }
    }

    auto [rendered_vector, rendered_indices_pos] = renderVector(data, indices_breaks);

    std::string rendered_index = renderIndexPos(rendered_indices_pos, indices_breaks);

    std::stringstream ss;
    ss << rendered_index << "\n" << rendered_vector;

    return ss.str();
}

// Iterate over a data storage object with value type Data. For each data element display the value and the metadata.
// begin_index: index of the first element to print
// max_size: print until the element with the index max_size-1
std::string dataObjectToStr(alpaka::concepts::IDataSource auto& data, uint32_t begin_index, uint32_t max_size)
{
    if (begin_index >= max_size)
    {
        throw std::out_of_range("begin_index needs to be smaller than end_index");
    }


    if (max_size > data.getExtents().product())
    {
        throw std::out_of_range("max_size is bigger than the size of data");
    }

    std::array names = {"index", "value", "local id", "block id", "global id", "chunk id", "chunk elem"};

    auto const name_width = std::string(*std::max_element(names.begin(), names.end(), [](auto const& s1, auto const& s2)
    {
        return std::string(s1).length() < std::string(s2).length();
    })).length();

    auto get_data_member = [](auto data_elem, uint32_t const data_elem_index, uint32_t const index)
    {
        if (index == 0)
            return data_elem_index;
        if (index == 1)
            return data_elem.value;
        if (index == 2)
            return data_elem.local_id;
        if (index == 3)
            return data_elem.block_id;
        if (index == 4)
            return data_elem.global_id;
        if (index == 5)
            return data_elem.chunk_index;
        if (index == 6)
            return data_elem.chunk_elem;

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

    auto value_width = std::to_string(std::max_element(vec_data.begin(), vec_data.end())->value).length();
    if (std::to_string(max_size).length() > value_width)
    {
        value_width = std::to_string(max_size).length();
    }

    for (auto i = begin_index; i < max_size; ++i)
    {
        auto idx = alpaka::Vec{i};
        for (auto eid = 0; eid < names.size(); ++eid)
        {
            ss_streams[eid] << std::setw(value_width) << get_data_member(data[idx], i, eid) << " ";
        }
    }

    std::stringstream ss_compiled;
    for (auto const& e : ss_streams)
    {
        ss_compiled << e.str() << "\n";
    }

    return ss_compiled.str();
}
