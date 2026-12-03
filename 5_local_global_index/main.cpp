#include <alpaka/alpaka.hpp>

#include <ostream>

#include "helper.hpp"
#include "shared_memory_helper.hpp"
#include "vector_print.hpp"

#ifdef DRAW_GRAPH_PNG
#    include "draw_data.hpp"
#endif

using Vec1D = alpaka::Vec<uint32_t, 1u>;

struct Data
{
    uint32_t local_id;
    uint32_t block_id;
    uint32_t global_id;
    uint32_t chunk_index;
    uint32_t chunk_elem;
    uint32_t value;

    auto operator<=>(const Data& other) const
    {
        return value <=> other.value;
    }

    bool operator==(Data const& other) const
    {
        return value == other.value;
    }

    int64_t operator-(const Data& other) const
    {
        return static_cast<int64_t>(this->value) - static_cast<int64_t>(other.value);
    }
};

std::ostream& operator<<(std::ostream& os, Data const& data)
{
    return os << data.value;
}

struct MetaData
{
    uint32_t num_blocks;
    uint32_t block_size;
};

template <uint32_t num_chunks, uint32_t chunk_size>
struct Kernel
{
    ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc,
                                  alpaka::concepts::IMdSpan<MetaData> auto metadata,
                                  alpaka::concepts::IMdSpan<Data> auto out)
    const
    {
        constexpr alpaka::CVec<uint32_t, chunk_size> chunk_extents{};

        uint32_t local_id = acc.getIdxWithin(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads).product();;
        uint32_t block_id = acc.getIdxWithin(alpaka::onAcc::origin::grid, alpaka::onAcc::unit::blocks).product();
        uint32_t global_id = acc.getIdxWithin(alpaka::onAcc::origin::grid, alpaka::onAcc::unit::threads).product();
        if (global_id == 0)
        {
            metadata[0].num_blocks = acc.getExtentsOf(alpaka::onAcc::origin::grid, alpaka::onAcc::unit::blocks).
                                         product();
            metadata[0].block_size = acc.getExtentsOf(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads).
                                         product();
        }

        auto shared_input_data = alpaka::onAcc::declareSharedMdArray<uint32_t, alpaka::uniqueId()>(acc, chunk_extents);

        uint32_t loop_counter = 0;
        for (alpaka::concepts::Vector auto chunk_elem : alpaka::onAcc::makeIdxMap(
                 acc, alpaka::onAcc::worker::linearThreadsInBlock, alpaka::IdxRange{chunk_extents}))
        {
            shared_input_data[chunk_elem] = chunk_elem.product() + loop_counter * 100000;
            ++loop_counter;
        }

        alpaka::onAcc::syncBlockThreads(acc);

        for (auto chunk_index : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearBlocksInGrid,
                                                          alpaka::IdxRange{num_chunks}))
        {
            for (auto chunk_elem : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearThreadsInBlock,
                                                             alpaka::IdxRange{chunk_extents}))
            {
                auto const global_data_idx = chunk_index * chunk_extents + chunk_elem;
                if (global_data_idx < out.getExtents())
                {
                    out[global_data_idx].value = shared_input_data[chunk_elem];
                    out[global_data_idx].local_id = local_id;
                    out[global_data_idx].block_id = block_id;
                    out[global_data_idx].global_id = global_id;
                    out[global_data_idx].chunk_index = chunk_index.product();
                    out[global_data_idx].chunk_elem = chunk_elem.product();
                }
            }
        }
    }
};

auto main() -> int
{
    constexpr uint32_t data_size = 100u;
    constexpr uint32_t frame_extent = 32u;

    // #################################################
    // select device
    // #################################################

    auto device_selector = alpaka::api::cuda + alpaka::deviceKind::nvidiaGpu;
    //auto device_selector = alpaka::api::host + alpaka::deviceKind::cpu;

    auto num_devices = device_selector.getDeviceCount();
    std::cout << "Number of available Devices: " << num_devices << "\n";

    if (num_devices == 0)
    {
        return EXIT_FAILURE;
    }

    alpaka::onHost::Device acc_device = device_selector.makeDevice(0);
    std::cout << "Device 0: " << acc_device.getName() << "\n";

    alpaka::onHost::Queue acc_queue = acc_device.makeQueue(alpaka::queueKind::blocking);

    // #################################################
    // allocate memory and apply transformation
    // #################################################

    auto extents = alpaka::CVec<uint32_t, data_size>{};

    auto acc_metadata = alpaka::onHost::alloc<MetaData>(acc_device, alpaka::CVec<uint32_t, 1>{});
    auto acc_out = alpaka::onHost::alloc<Data>(acc_device, extents);

    constexpr uint32_t num_frames = alpaka::divCeil(data_size, frame_extent);
    check_rt(num_frames * frame_extent >= data_size);

    std::cout << "Data size: " << data_size << "\n";
    std::cout << "Use " << num_frames << " FrameSpecs with a size of " << frame_extent << "\n";

    // define a specific frameSpec size and number of frameSpecs
    auto frame_spec = alpaka::onHost::FrameSpec{num_frames, alpaka::CVec<uint32_t, frame_extent>{}};
    acc_queue.enqueue(frame_spec, alpaka::KernelBundle{Kernel<num_frames, frame_extent>{}, acc_metadata, acc_out});

    auto host_metadata = alpaka::onHost::allocHost<MetaData>(alpaka::CVec<uint32_t, 1>{});
    auto host_out = alpaka::onHost::allocHost<Data>(data_size);

    alpaka::onHost::memcpy(acc_queue, host_metadata, acc_metadata);
    alpaka::onHost::memcpy(acc_queue, host_out, acc_out);
    alpaka::onHost::wait(acc_queue);

    std::cout << "Use " << host_metadata[0].num_blocks << " Thread Blocks with a size of " << host_metadata[0].
        block_size << "\n";

    // #################################################
    // verify result
    // #################################################

    if (data_size <= 100)
    {
        std::cout << "\n" << dataSourceToStr(host_out) << "\n\n";
    }
    std::cout << dataSourceToStrSparse(host_out) << "\n";

    // Uncomment me view the metadata stored in each Data object.
    // 0 and host_out.getExtents().product() defines index range, which will be printed.
    // If your data_size value is too high, you need to restrict the index range by yourself.
    //std::cout << dataObjectToStr(host_out, 0, host_out.getExtents().product()) << "\n";

#ifdef DRAW_GRAPH_PNG
    drawGraphPNG(host_out);
#endif

    return 0;
}
