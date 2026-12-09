#include <alpaka/alpaka.hpp>

#include <ostream>

#include "metadata.hpp"
#include "helper.hpp"
#include "vector_print.hpp"
#include "verify.hpp"

struct Kernel
{
    ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc,
                                  alpaka::concepts::CVector auto chunk_extents,
                                  alpaka::concepts::Vector auto num_chunks,
                                  alpaka::concepts::IMdSpan<uint32_t> auto out,
                                  alpaka::concepts::IMdSpan<ElementMetaData> auto elem_metadata,
                                  alpaka::concepts::IMdSpan<GeneralMetaData> auto metadata
    )
    const
    {
        // #################################################
        // collect meta data
        // #################################################

        // All this information are not required for the actual functionality.
        // They are collected to better understand how chunking and the actual mapping
        // to the target hardware works.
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

        // #################################################
        // shared memory allocation
        // #################################################

        // we use the shared memory to speed up the repeating read operation of the user data
        auto shared_input_data = alpaka::onAcc::declareSharedMdArray<uint32_t, alpaka::uniqueId()>(acc, chunk_extents);


        // Stores the meta information, if a hardware thread processed a chunk element beside another element.
        // (Only for understanding)
        auto shared_loop_counter = alpaka::onAcc::declareSharedMdArray<
            uint32_t, alpaka::uniqueId()>(acc, chunk_extents);

        // #################################################
        // shared memory initialization
        // #################################################

        for (uint32_t loop_counter = 0; alpaka::concepts::Vector auto chunk_elem : alpaka::onAcc::makeIdxMap(
                 acc, alpaka::onAcc::worker::linearThreadsInBlock, alpaka::IdxRange{chunk_extents}))
        {
            shared_input_data[chunk_elem] = chunk_elem.product();


            shared_loop_counter[chunk_elem] = loop_counter;
            ++loop_counter;
        }

        alpaka::onAcc::syncBlockThreads(acc);

        // #################################################
        // write local data to global memory
        // #################################################

        for (auto chunk_index : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearBlocksInGrid,
                                                          alpaka::IdxRange{num_chunks}))
        {
            for (auto chunk_elem : alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::linearThreadsInBlock,
                                                             alpaka::IdxRange{chunk_extents}))
            {
                auto const global_chunk_index = chunk_index * chunk_extents + chunk_elem;
                if (global_chunk_index < out.getExtents())
                {
                    out[global_chunk_index] = shared_input_data[chunk_elem];


                    elem_metadata[global_chunk_index].loop_counter = shared_loop_counter[chunk_elem];
                    elem_metadata[global_chunk_index].local_id = local_id;
                    elem_metadata[global_chunk_index].block_id = block_id;
                    elem_metadata[global_chunk_index].global_id = global_id;
                    elem_metadata[global_chunk_index].chunk_index = chunk_index.product();
                    elem_metadata[global_chunk_index].chunk_elem = chunk_elem.product();
                }
            }
        }
    }
};

auto main() -> int
{
    constexpr uint32_t data_size = 23u;
    constexpr uint32_t frame_size = 5u;

    // #################################################
    // select device
    // #################################################

    auto device_selector = alpaka::api::cuda + alpaka::deviceKind::nvidiaGpu;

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

    auto acc_out = alpaka::onHost::alloc<uint32_t>(acc_device, extents);
    auto acc_element_metadata = alpaka::onHost::alloc<ElementMetaData>(acc_device, extents);
    auto acc_metadata = alpaka::onHost::alloc<GeneralMetaData>(acc_device, alpaka::CVec<uint32_t, 1>{});

    constexpr alpaka::Vec<uint32_t, 1> num_frames{alpaka::divCeil(data_size, frame_size)};
    check(num_frames.product() * frame_size >= data_size);

    std::cout << "Data size: " << data_size << "\n";
    std::cout << "Use " << num_frames.product() << " FrameSpecs with a size of " << frame_size << "\n";

    // define a specific frameSpec size and number of frameSpecs
    alpaka::CVec<uint32_t, frame_size> frame_extent{};
    auto constexpr frame_spec = alpaka::onHost::FrameSpec{num_frames, frame_extent};
    acc_queue.enqueue(frame_spec, alpaka::KernelBundle{
                          Kernel{}, frame_extent, num_frames, acc_out, acc_element_metadata, acc_metadata
                      });

    auto host_out = alpaka::onHost::allocHost<uint32_t>(extents);
    auto host_element_metadata = alpaka::onHost::allocHost<ElementMetaData>(extents);
    auto host_metadata = alpaka::onHost::allocHost<GeneralMetaData>(alpaka::CVec<uint32_t, 1>{});

    alpaka::onHost::memcpy(acc_queue, host_out, acc_out);
    alpaka::onHost::memcpy(acc_queue, host_element_metadata, acc_element_metadata);
    alpaka::onHost::memcpy(acc_queue, host_metadata, acc_metadata);
    alpaka::onHost::wait(acc_queue);

    std::cout << "Use " << host_metadata[0].num_blocks << " Thread Blocks with a size of " << host_metadata[0].
        block_size << "\n";

    // #################################################
    // verify result
    // #################################################

    std::cout << "\n" << dataSourceToStr(host_out) << "\n";

    // Uncomment me to view the metadata stored in each Data object.
    // 0 and host_out.getExtents().product() defines index range, which will be printed.
    // If your data_size value is too high, you need to restrict the index range by yourself.
    // std::cout << elemMetaDataToStr(host_out, host_element_metadata, 0, host_out.getExtents().product()) << "\n";

    if (verify(host_out, frame_size))
    {
        std::cout << "Result is correct\n";
        return EXIT_SUCCESS;
    }
    std::cout << "Result is wrong\n";
    return EXIT_FAILURE;
}
