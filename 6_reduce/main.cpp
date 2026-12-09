#include <alpaka/alpaka.hpp>

#include <ostream>


#include "helper.hpp"
#include "reduce_helper.hpp"

struct Kernel
{
    ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc,
                                  alpaka::concepts::CVector auto chunk_extents,
                                  alpaka::concepts::Vector auto num_chunks,
                                  alpaka::concepts::IMdSpan<uint32_t> auto in,
                                  alpaka::concepts::IMdSpan<uint32_t> auto out
    ) const
    {
        auto shared_input_data = alpaka::onAcc::declareSharedMdArray<uint32_t, alpaka::uniqueId()>(acc, chunk_extents);

        // TODO: Task1 Implement a chunk-based reduction. Each chunk must add its partial sum to the total sum out.
        // The size of in is a multiple of chunk_size.
        // TODO: Extend the kernel from Task 1 to reduce an input of arbitrary size. Therefore, the last chunk may
        // not contain chunk_size elements.

        // Each chunk needs to add its partial sum to total sum.
        // The operation needs to be atomic, otherwise two chunks could read the same value at the same time, and
        // it's partial sum to it. Therefore one chunk overwrites the result of the other value which is a race
        // condition.
        if (acc.getIdxWithin(alpaka::onAcc::origin::block, alpaka::onAcc::unit::threads).product() == 0)
        {
            alpaka::onAcc::atomicAdd(acc, &out[0], shared_input_data[0], alpaka::onAcc::scope::device);
        }
        alpaka::onAcc::syncBlockThreads(acc);
    }
};

auto main() -> int
{
    constexpr uint32_t frame_size = 8u;
    constexpr uint32_t data_size = 32u;

    // TODO: remove me for task 2
    check(data_size % frame_size == 0);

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
                          Kernel{}, frame_extent, num_frames, acc_in, acc_out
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
