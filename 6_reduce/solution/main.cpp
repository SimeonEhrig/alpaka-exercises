#include <alpaka/alpaka.hpp>

#include <ostream>


#include "helper.hpp"
#include "reduce_helper.hpp"

// kernel which can only reduce an input with a size which is the multiple of chunk size
struct ChunkSizeKernel
{
    ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc,
                                  alpaka::concepts::CVector auto chunk_extents,
                                  alpaka::concepts::Vector auto num_chunks,
                                  alpaka::concepts::IMdSpan<uint32_t> auto in,
                                  alpaka::concepts::IMdSpan<uint32_t> auto out
    ) const
    {
        auto shared_input_data = alpaka::onAcc::declareSharedMdArray<uint32_t, alpaka::uniqueId()>(acc, chunk_extents);

        for (alpaka::concepts::Vector auto chunk_index : alpaka::onAcc::makeIdxMap(
                 acc, alpaka::onAcc::worker::linearBlocksInGrid, alpaka::IdxRange{num_chunks}))
        {
            for (alpaka::concepts::Vector auto chunk_elem : alpaka::onAcc::makeIdxMap(
                     acc, alpaka::onAcc::worker::linearThreadsInBlock, alpaka::IdxRange{chunk_extents}))
            {
                shared_input_data[chunk_elem] = in[chunk_index * chunk_extents + chunk_elem];
            }

            alpaka::onAcc::syncBlockThreads(acc);

            // the elem_offset needs to be calculated before local threads a assigned to chunk elements
            for (uint32_t elem_offset = (chunk_extents[0] / 2); elem_offset > 0; elem_offset /= 2)
            {
                // if we have enough execution unit, each thread process only one element and for loop
                // does not loop. Actual it works like an if statement. It checks if a local thread still
                // inside the reduced chunk.
                for (alpaka::concepts::Vector auto chunk_elem : alpaka::onAcc::makeIdxMap(
                         acc, alpaka::onAcc::worker::linearThreadsInBlock, alpaka::IdxRange{elem_offset}))
                {
                    shared_input_data[chunk_elem] += shared_input_data[chunk_elem + elem_offset];
                }
                alpaka::onAcc::syncBlockThreads(acc);
            }

            if (acc.getIdxWithin(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads).product() == 0)
            {
                alpaka::onAcc::atomicAdd(acc, &out[0], shared_input_data[0], alpaka::onAcc::scope::device);
            }
            alpaka::onAcc::syncBlockThreads(acc);
        }
    }
};

// kernel which can reduce an input with an arbitrary size
struct VariableSizeKernel
{
    ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc,
                                  alpaka::concepts::CVector auto chunk_extents,
                                  alpaka::concepts::Vector auto num_chunks,
                                  alpaka::concepts::IMdSpan<uint32_t> auto in,
                                  alpaka::concepts::IMdSpan<uint32_t> auto out
    ) const
    {
        auto shared_input_data = alpaka::onAcc::declareSharedMdArray<uint32_t, alpaka::uniqueId()>(acc, chunk_extents);
        uint32_t const in_size = in.getExtents().product();

        for (alpaka::concepts::Vector auto chunk_index : alpaka::onAcc::makeIdxMap(
                 acc, alpaka::onAcc::worker::linearBlocksInGrid, alpaka::IdxRange{num_chunks}))
        {
            for (alpaka::concepts::Vector auto chunk_elem : alpaka::onAcc::makeIdxMap(
                     acc, alpaka::onAcc::worker::linearThreadsInBlock, alpaka::IdxRange{chunk_extents}))
            {
                shared_input_data[chunk_elem] = in[chunk_index * chunk_extents + chunk_elem];
            }

            alpaka::onAcc::syncBlockThreads(acc);

            for (uint32_t elem_offset = (chunk_extents[0] / 2); elem_offset > 0; elem_offset /= 2)
            {
                for (alpaka::concepts::Vector auto chunk_elem : alpaka::onAcc::makeIdxMap(
                         acc, alpaka::onAcc::worker::linearThreadsInBlock, alpaka::IdxRange{elem_offset}))
                {
                    // Check if the elements of the last chunk are inside the element range.
                    // We only need to check the right half of the chunk is inside the range.
                    // If left side is in range or not, does not matter. In any case add
                    // operation is performed.
                    if ((chunk_index * chunk_extents + chunk_elem) + elem_offset < in_size)
                    {
                        shared_input_data[chunk_elem] += shared_input_data[chunk_elem + elem_offset];
                    }
                }
                alpaka::onAcc::syncBlockThreads(acc);
            }

            if (acc.getIdxWithin(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads).product() == 0)
            {
                alpaka::onAcc::atomicAdd(acc, &out[0], shared_input_data[0], alpaka::onAcc::scope::device);
            }
            alpaka::onAcc::syncBlockThreads(acc);
        }
    }
};

auto main() -> int
{
    constexpr uint32_t frame_size = 8u;
    constexpr uint32_t data_size = 35u;

    //check(data_size % frame_size == 0);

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

    alpaka::CVec<uint32_t, data_size> extent{};

    alpaka::onHost::SharedBuffer host_in = alpaka::onHost::allocHost<uint32_t>(extent);
    constexpr uint32_t seed = 42;
    rand_init_dataStorage(host_in, seed);
    std::cout << "Seed: " << seed << "\n";
    std::cout << "Input data: " << dataSourceToStr(host_in) << "\n\n";

    alpaka::onHost::SharedBuffer acc_in = alpaka::onHost::alloc<uint32_t>(acc_device, extent);
    alpaka::onHost::SharedBuffer host_out = alpaka::onHost::allocHost<uint32_t>(alpaka::CVec<uint32_t, 1>{});
    alpaka::onHost::SharedBuffer acc_out = alpaka::onHost::alloc<uint32_t>(acc_device, alpaka::CVec<uint32_t, 1>{});

    alpaka::onHost::fill(acc_queue, acc_out, uint32_t{0});
    alpaka::onHost::memcpy(acc_queue, acc_in, host_in);

    constexpr alpaka::Vec<uint32_t, 1> num_frames{alpaka::divCeil(data_size, frame_size)};
    check(num_frames.product() * frame_size >= data_size);

    std::cout << "Data size: " << data_size << "\n";
    std::cout << "Use " << num_frames.product() << " FrameSpecs with a size of " << frame_size << "\n\n";

    alpaka::CVec<uint32_t, frame_size> frame_extent{};
    auto constexpr frame_spec = alpaka::onHost::FrameSpec{num_frames, frame_extent};

    acc_queue.enqueue(frame_spec, alpaka::KernelBundle{
                          VariableSizeKernel{}, frame_extent, num_frames, acc_in, acc_out
                      });

    alpaka::onHost::memcpy(acc_queue, host_out, acc_out);
    alpaka::onHost::wait(acc_queue);


    uint32_t expected_result = 0;
    for (uint32_t const v : host_in)
    {
        expected_result += v;
    }

    if (expected_result == host_out[0])
    {
        std::cout << "The reduction is correct!\n";
        return EXIT_SUCCESS;
    }

    std::cout << "The reduction is wrong!\n";
    std::cout << "Expected result  : " << expected_result << "\n";
    std::cout << "Calculated result: " << host_out[0] << "\n";
    return EXIT_FAILURE;
}
