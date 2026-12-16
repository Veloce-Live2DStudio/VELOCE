#include <iostream>
#include <fstream>
#include <vector>
#include <iterator>
#include <limits>
#include <cstring>
#include <new>

#include "Live2DCubismCore.h"

struct AlignedBlock {
    void* data;
    std::size_t alignment;

    AlignedBlock(std::size_t size, std::size_t align)
        : data(::operator new(size, std::align_val_t{align}, std::nothrow)),
          alignment(align) {}

    ~AlignedBlock() {
        if (data) {
            ::operator delete(data, std::align_val_t{alignment});
        }
    }
};

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: cubism-core-probe <model.moc3>\n";
        return 1;
    }

    std::ifstream file(argv[1], std::ios::binary);

    if (!file) {
        std::cerr << "ERROR: Cannot open MOC3 file.\n";
        return 1;
    }

    std::vector<unsigned char> bytes(
        std::istreambuf_iterator<char>(file),
        {}
    );

    if (bytes.empty() ||
        bytes.size() > std::numeric_limits<unsigned int>::max()) {
        std::cerr << "ERROR: Invalid MOC3 file size.\n";
        return 1;
    }

    std::cout << "=== VELOCE CUBISM CORE PROBE ===\n";
    std::cout << "Core version: 0x" << std::hex
              << csmGetVersion() << std::dec << "\n";
    std::cout << "MOC3 size: " << bytes.size() << " bytes\n";
    std::cout << "Latest supported MOC version: "
              << csmGetLatestMocVersion() << "\n";

    AlignedBlock mocMemory(bytes.size(), csmAlignofMoc);

    if (!mocMemory.data) {
        std::cerr << "ERROR: Cannot allocate aligned MOC memory.\n";
        return 1;
    }

    std::memcpy(mocMemory.data, bytes.data(), bytes.size());

    const unsigned int mocSize =
        static_cast<unsigned int>(bytes.size());

    const auto mocVersion =
        csmGetMocVersion(mocMemory.data, mocSize);

    std::cout << "MOC version: " << mocVersion << "\n";

    if (!csmHasMocConsistency(mocMemory.data, mocSize)) {
        std::cerr << "ERROR: Cubism rejected MOC consistency.\n";
        return 2;
    }

    std::cout << "[OK] MOC consistency verified.\n";

    csmMoc* moc =
        csmReviveMocInPlace(mocMemory.data, mocSize);

    if (!moc) {
        std::cerr << "ERROR: Cannot revive MOC.\n";
        return 3;
    }

    std::cout << "[OK] MOC revived.\n";

    const unsigned int modelSize = csmGetSizeofModel(moc);

    if (modelSize == 0) {
        std::cerr << "ERROR: Invalid model memory size.\n";
        return 4;
    }

    std::cout << "Model memory required: "
              << modelSize << " bytes\n";

    AlignedBlock modelMemory(modelSize, csmAlignofModel);

    if (!modelMemory.data) {
        std::cerr << "ERROR: Cannot allocate aligned model memory.\n";
        return 5;
    }

    csmModel* model = csmInitializeModelInPlace(
        moc,
        modelMemory.data,
        modelSize
    );

    if (!model) {
        std::cerr << "ERROR: Cannot initialize model.\n";
        return 6;
    }

    std::cout << "[OK] Model initialized.\n";
    std::cout << "Parameters: "
              << csmGetParameterCount(model) << "\n";
    std::cout << "Parts: "
              << csmGetPartCount(model) << "\n";
    std::cout << "Drawables: "
              << csmGetDrawableCount(model) << "\n";

    std::cout << "\nSUCCESS: Cubism Core loaded the model.\n";
    return 0;
}
