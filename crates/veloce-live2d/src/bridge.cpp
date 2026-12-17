
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "Live2DCubismCore.h"

struct AlignedMemory {
    void* data = nullptr;
    std::size_t alignment = 0;

    AlignedMemory(std::size_t size, std::size_t align)
        : alignment(align) {
        data = ::operator new(
            size,
            std::align_val_t{align},
            std::nothrow
        );

        if (!data) {
            throw std::bad_alloc();
        }
    }

    ~AlignedMemory() {
        if (data) {
            ::operator delete(data, std::align_val_t{alignment});
        }
    }

    AlignedMemory(const AlignedMemory&) = delete;
    AlignedMemory& operator=(const AlignedMemory&) = delete;
};

struct VeloceCubismModel {
    std::unique_ptr<AlignedMemory> moc_memory;
    std::unique_ptr<AlignedMemory> model_memory;

    csmMoc* moc = nullptr;
    csmModel* model = nullptr;

    unsigned int moc_version = 0;
    unsigned int core_version = 0;
};

static thread_local std::string last_error;

extern "C" {

const char* veloce_cubism_last_error() {
    return last_error.c_str();
}

VeloceCubismModel* veloce_cubism_load(const char* path) {
    last_error.clear();

    try {
        if (!path || !*path) {
            throw std::runtime_error("Invalid model path");
        }

        std::ifstream file(path, std::ios::binary);

        if (!file) {
            throw std::runtime_error("Cannot open MOC3 file");
        }

        std::vector<unsigned char> bytes(
            std::istreambuf_iterator<char>(file), {}
        );

        if (bytes.empty() ||
            bytes.size() > std::numeric_limits<unsigned int>::max()) {
            throw std::runtime_error("Invalid MOC3 file size");
        }

        auto result = std::make_unique<VeloceCubismModel>();
        result->core_version = csmGetVersion();

        const auto size = static_cast<unsigned int>(bytes.size());

        result->moc_memory = std::make_unique<AlignedMemory>(
            bytes.size(), csmAlignofMoc
        );

        std::memcpy(
            result->moc_memory->data,
            bytes.data(),
            bytes.size()
        );

        result->moc_version = csmGetMocVersion(
            result->moc_memory->data, size
        );

        if (!csmHasMocConsistency(result->moc_memory->data, size)) {
            throw std::runtime_error("Cubism rejected MOC consistency");
        }

        result->moc = csmReviveMocInPlace(
            result->moc_memory->data, size
        );

        if (!result->moc) {
            throw std::runtime_error("Cannot revive MOC");
        }

        const unsigned int model_size = csmGetSizeofModel(result->moc);

        if (model_size == 0) {
            throw std::runtime_error("Invalid model memory size");
        }

        result->model_memory = std::make_unique<AlignedMemory>(
            model_size, csmAlignofModel
        );

        result->model = csmInitializeModelInPlace(
            result->moc,
            result->model_memory->data,
            model_size
        );

        if (!result->model) {
            throw std::runtime_error("Cannot initialize Cubism model");
        }

        // Initial Cubism model update.
        csmUpdateModel(result->model);

        return result.release();
    }
    catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
    catch (...) {
        last_error = "Unknown native Cubism error";
        return nullptr;
    }
}

void veloce_cubism_destroy(VeloceCubismModel* handle) {
    delete handle;
}

unsigned int veloce_cubism_core_version(
    const VeloceCubismModel* handle
) {
    return handle ? handle->core_version : 0;
}

unsigned int veloce_cubism_moc_version(
    const VeloceCubismModel* handle
) {
    return handle ? handle->moc_version : 0;
}

int veloce_cubism_parameter_count(const VeloceCubismModel* handle) {
    return handle && handle->model
        ? csmGetParameterCount(handle->model) : -1;
}

int veloce_cubism_parameter_id_length(
    const VeloceCubismModel* handle,
    int parameter_index
) {
    if (!handle || !handle->model) return -1;

    const int count = csmGetParameterCount(handle->model);
    if (parameter_index < 0 || parameter_index >= count) return -1;

    const char** ids = csmGetParameterIds(handle->model);
    if (!ids || !ids[parameter_index]) return -1;

    return static_cast<int>(std::strlen(ids[parameter_index]));
}

int veloce_cubism_copy_parameter_id(
    const VeloceCubismModel* handle,
    int parameter_index,
    char* output,
    int output_capacity
) {
    if (!handle || !handle->model || !output || output_capacity <= 0) {
        return -1;
    }

    const int count = csmGetParameterCount(handle->model);
    if (parameter_index < 0 || parameter_index >= count) return -1;

    const char** ids = csmGetParameterIds(handle->model);
    if (!ids || !ids[parameter_index]) return -1;

    const std::size_t length = std::strlen(ids[parameter_index]);
    if (length + 1 > static_cast<std::size_t>(output_capacity)) return -1;

    std::memcpy(output, ids[parameter_index], length + 1);
    return static_cast<int>(length);
}

float veloce_cubism_parameter_value(
    const VeloceCubismModel* handle,
    int parameter_index,
    int value_kind
) {
    if (!handle || !handle->model) return std::numeric_limits<float>::quiet_NaN();

    const int count = csmGetParameterCount(handle->model);
    if (parameter_index < 0 || parameter_index >= count) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    const float* values = nullptr;

    switch (value_kind) {
        case 0:
            values = csmGetParameterValues(handle->model);
            break;
        case 1:
            values = csmGetParameterMinimumValues(handle->model);
            break;
        case 2:
            values = csmGetParameterMaximumValues(handle->model);
            break;
        case 3:
            values = csmGetParameterDefaultValues(handle->model);
            break;
        default:
            return std::numeric_limits<float>::quiet_NaN();
    }

    return values ? values[parameter_index]
                  : std::numeric_limits<float>::quiet_NaN();
}

int veloce_cubism_set_parameter_value(
    VeloceCubismModel* handle,
    int parameter_index,
    float value
) {
    if (!handle || !handle->model || !std::isfinite(value)) return -1;

    const int count = csmGetParameterCount(handle->model);
    if (parameter_index < 0 || parameter_index >= count) return -1;

    float* values = csmGetParameterValues(handle->model);
    const float* minimums = csmGetParameterMinimumValues(handle->model);
    const float* maximums = csmGetParameterMaximumValues(handle->model);

    if (!values || !minimums || !maximums) return -1;

    if (value < minimums[parameter_index]) value = minimums[parameter_index];
    if (value > maximums[parameter_index]) value = maximums[parameter_index];

    values[parameter_index] = value;
    return 0;
}

int veloce_cubism_update_model(VeloceCubismModel* handle) {
    if (!handle || !handle->model) return -1;

    csmUpdateModel(handle->model);
    return 0;
}

int veloce_cubism_part_count(const VeloceCubismModel* handle) {
    return handle && handle->model
        ? csmGetPartCount(handle->model) : -1;
}

int veloce_cubism_drawable_count(const VeloceCubismModel* handle) {
    return handle && handle->model
        ? csmGetDrawableCount(handle->model) : -1;
}

// Returns the vertex count for a drawable.
int veloce_cubism_drawable_vertex_count(
    const VeloceCubismModel* handle,
    int drawable_index
) {
    if (!handle || !handle->model ||
        drawable_index < 0 ||
        drawable_index >= csmGetDrawableCount(handle->model)) {
        return -1;
    }

    const int* counts = csmGetDrawableVertexCounts(handle->model);
    return counts ? counts[drawable_index] : -1;
}

// Returns the triangle index count for a drawable.
int veloce_cubism_drawable_index_count(
    const VeloceCubismModel* handle,
    int drawable_index
) {
    if (!handle || !handle->model ||
        drawable_index < 0 ||
        drawable_index >= csmGetDrawableCount(handle->model)) {
        return -1;
    }

    const int* counts = csmGetDrawableIndexCounts(handle->model);
    return counts ? counts[drawable_index] : -1;
}

// Copies vertex positions as consecutive X,Y float pairs.
int veloce_cubism_copy_vertices(
    const VeloceCubismModel* handle,
    int drawable_index,
    float* output,
    int output_float_count
) {
    if (!handle || !handle->model || !output || output_float_count < 0) {
        return -1;
    }

    const int drawable_count = csmGetDrawableCount(handle->model);

    if (drawable_index < 0 || drawable_index >= drawable_count) {
        return -1;
    }

    const int* counts = csmGetDrawableVertexCounts(handle->model);
    const csmVector2** positions =
        csmGetDrawableVertexPositions(handle->model);

    if (!counts || !positions || !positions[drawable_index]) {
        return -1;
    }

    const int vertex_count = counts[drawable_index];

    if (vertex_count < 0 ||
        vertex_count > output_float_count / 2) {
        return -1;
    }

    for (int i = 0; i < vertex_count; ++i) {
        output[i * 2] = positions[drawable_index][i].X;
        output[i * 2 + 1] = positions[drawable_index][i].Y;
    }

    return vertex_count * 2;
}

// Copies texture coordinates as consecutive U,V float pairs.
int veloce_cubism_copy_uvs(
    const VeloceCubismModel* handle,
    int drawable_index,
    float* output,
    int output_float_count
) {
    if (!handle || !handle->model || !output || output_float_count < 0) {
        return -1;
    }

    const int drawable_count = csmGetDrawableCount(handle->model);

    if (drawable_index < 0 || drawable_index >= drawable_count) {
        return -1;
    }

    const int* counts = csmGetDrawableVertexCounts(handle->model);
    const csmVector2** uvs = csmGetDrawableVertexUvs(handle->model);

    if (!counts || !uvs || !uvs[drawable_index]) {
        return -1;
    }

    const int vertex_count = counts[drawable_index];

    if (vertex_count < 0 ||
        vertex_count > output_float_count / 2) {
        return -1;
    }

    for (int i = 0; i < vertex_count; ++i) {
        output[i * 2] = uvs[drawable_index][i].X;
        output[i * 2 + 1] = uvs[drawable_index][i].Y;
    }

    return vertex_count * 2;
}

// Copies triangle indices as uint16 values.
int veloce_cubism_copy_indices(
    const VeloceCubismModel* handle,
    int drawable_index,
    std::uint16_t* output,
    int output_index_count
) {
    if (!handle || !handle->model || !output || output_index_count < 0) {
        return -1;
    }

    const int drawable_count = csmGetDrawableCount(handle->model);

    if (drawable_index < 0 || drawable_index >= drawable_count) {
        return -1;
    }

    const int* counts = csmGetDrawableIndexCounts(handle->model);
    const unsigned short** indices =
        csmGetDrawableIndices(handle->model);

    if (!counts || !indices || !indices[drawable_index]) {
        return -1;
    }

    const int index_count = counts[drawable_index];

    if (index_count < 0 || index_count > output_index_count) {
        return -1;
    }

    for (int i = 0; i < index_count; ++i) {
        output[i] = indices[drawable_index][i];
    }

    return index_count;
}

// Returns the length of a drawable ID, excluding the null terminator.
int veloce_cubism_drawable_id_length(
    const VeloceCubismModel* handle,
    int drawable_index
) {
    if (!handle || !handle->model) return -1;

    const int count = csmGetDrawableCount(handle->model);
    if (drawable_index < 0 || drawable_index >= count) return -1;

    const char** ids = csmGetDrawableIds(handle->model);

    if (!ids || !ids[drawable_index]) return -1;

    const std::size_t length = std::strlen(ids[drawable_index]);

    if (length > static_cast<std::size_t>(
        std::numeric_limits<int>::max()
    )) return -1;

    return static_cast<int>(length);
}

// Copies a drawable ID, including its null terminator.
int veloce_cubism_copy_drawable_id(
    const VeloceCubismModel* handle,
    int drawable_index,
    char* output,
    int output_capacity
) {
    if (!handle || !handle->model || !output || output_capacity <= 0) {
        return -1;
    }

    const int length = veloce_cubism_drawable_id_length(
        handle, drawable_index
    );

    if (length < 0 || output_capacity <= length) return -1;

    const char** ids = csmGetDrawableIds(handle->model);

    std::memcpy(output, ids[drawable_index],
        static_cast<std::size_t>(length) + 1);

    return length;
}

// Generic drawable integer metadata.
static int veloce_cubism_drawable_int(
    const VeloceCubismModel* handle,
    int drawable_index,
    int field
) {
    if (!handle || !handle->model) return -1;

    const int count = csmGetDrawableCount(handle->model);
    if (drawable_index < 0 || drawable_index >= count) return -1;

    const int* values = nullptr;

    switch (field) {
        case 0:
            values = csmGetDrawableTextureIndices(handle->model);
            break;
        case 1:
            values = csmGetDrawableDrawOrders(handle->model);
            break;
        case 2:
            values = csmGetDrawableBlendModes(handle->model);
            break;
        case 3:
            values = csmGetDrawableParentPartIndices(handle->model);
            break;
        case 4:
            values = csmGetDrawableMaskCounts(handle->model);
            break;
        default:
            return -1;
    }

    return values ? values[drawable_index] : -1;
}

int veloce_cubism_drawable_texture_index(
    const VeloceCubismModel* h, int i
) {
    return veloce_cubism_drawable_int(h, i, 0);
}

int veloce_cubism_drawable_draw_order(
    const VeloceCubismModel* h, int i
) {
    return veloce_cubism_drawable_int(h, i, 1);
}

int veloce_cubism_drawable_blend_mode(
    const VeloceCubismModel* h, int i
) {
    return veloce_cubism_drawable_int(h, i, 2);
}

int veloce_cubism_drawable_parent_part(
    const VeloceCubismModel* handle,
    int drawable_index
) {
    if (!handle || !handle->model) return -2;

    const int count = csmGetDrawableCount(handle->model);

    if (drawable_index < 0 || drawable_index >= count) {
        return -2;
    }

    const int* values =
        csmGetDrawableParentPartIndices(handle->model);

    if (!values) return -2;

    // -1 is a valid value: drawable without a parent part.
    return values[drawable_index];
}

int veloce_cubism_drawable_mask_count(
    const VeloceCubismModel* h, int i
) {
    return veloce_cubism_drawable_int(h, i, 4);
}

// Returns constant or dynamic drawable flags.
int veloce_cubism_drawable_flags(
    const VeloceCubismModel* handle,
    int drawable_index,
    int dynamic
) {
    if (!handle || !handle->model) return -1;

    const int count = csmGetDrawableCount(handle->model);
    if (drawable_index < 0 || drawable_index >= count) return -1;

    const csmFlags* flags = dynamic
        ? csmGetDrawableDynamicFlags(handle->model)
        : csmGetDrawableConstantFlags(handle->model);

    return flags ? static_cast<int>(flags[drawable_index]) : -1;
}

// Returns drawable opacity.
float veloce_cubism_drawable_opacity(
    const VeloceCubismModel* handle,
    int drawable_index
) {
    if (!handle || !handle->model) return -1.0f;

    const int count = csmGetDrawableCount(handle->model);
    if (drawable_index < 0 || drawable_index >= count) return -1.0f;

    const float* values = csmGetDrawableOpacities(handle->model);

    return values ? values[drawable_index] : -1.0f;
}

// Copies mask drawable indices.
int veloce_cubism_copy_drawable_masks(
    const VeloceCubismModel* handle,
    int drawable_index,
    int* output,
    int output_capacity
) {
    if (!handle || !handle->model || !output || output_capacity < 0) {
        return -1;
    }

    const int count = csmGetDrawableCount(handle->model);

    if (drawable_index < 0 || drawable_index >= count) return -1;

    const int* mask_counts = csmGetDrawableMaskCounts(handle->model);
    const int** masks = csmGetDrawableMasks(handle->model);

    if (!mask_counts || !masks) return -1;

    const int mask_count = mask_counts[drawable_index];

    if (mask_count < 0 || mask_count > output_capacity) return -1;

    if (mask_count == 0) return 0;

    if (!masks[drawable_index]) return -1;

    std::memcpy(
        output,
        masks[drawable_index],
        static_cast<std::size_t>(mask_count) * sizeof(int)
    );

    return mask_count;
}

// Copies four components of a drawable color.
// Copies Cubism Core render orders.
int veloce_cubism_copy_render_orders(
    const VeloceCubismModel* handle,
    int* output,
    int output_capacity
) {
    if (!handle || !handle->model || !output || output_capacity < 0) {
        return -1;
    }

    const int count = csmGetDrawableCount(handle->model);

    if (count < 0 || output_capacity < count) {
        return -1;
    }

    const int* orders = csmGetRenderOrders(handle->model);

    if (!orders) {
        return -1;
    }

    std::memcpy(
        output,
        orders,
        static_cast<std::size_t>(count) * sizeof(int)
    );

    return count;
}

int veloce_cubism_copy_drawable_color(
    const VeloceCubismModel* handle,
    int drawable_index,
    int screen_color,
    float* output,
    int output_capacity
) {
    if (!handle || !handle->model || !output || output_capacity < 4) {
        return -1;
    }

    const int count = csmGetDrawableCount(handle->model);

    if (drawable_index < 0 || drawable_index >= count) return -1;

    const csmVector4* colors = screen_color
        ? csmGetDrawableScreenColors(handle->model)
        : csmGetDrawableMultiplyColors(handle->model);

    if (!colors) return -1;

    const csmVector4& color = colors[drawable_index];

    output[0] = color.X;
    output[1] = color.Y;
    output[2] = color.Z;
    output[3] = color.W;

    return 4;
}

int veloce_cubism_copy_drawable_frame(
    const VeloceCubismModel* handle,
    int drawable_index,
    float* positions_output,
    int position_float_capacity,
    int* dynamic_flags_output,
    float* opacity_output,
    float* multiply_color_output,
    float* screen_color_output
) {
    if (!handle || !handle->model || !positions_output ||
        !dynamic_flags_output || !opacity_output ||
        !multiply_color_output || !screen_color_output ||
        position_float_capacity < 0) {
        return -1;
    }

    const int count = csmGetDrawableCount(handle->model);
    if (drawable_index < 0 || drawable_index >= count) return -1;

    const int* vertex_counts = csmGetDrawableVertexCounts(handle->model);
    const csmVector2** positions =
        csmGetDrawableVertexPositions(handle->model);
    const csmFlags* dynamic_flags =
        csmGetDrawableDynamicFlags(handle->model);
    const float* opacities = csmGetDrawableOpacities(handle->model);
    const csmVector4* multiply_colors =
        csmGetDrawableMultiplyColors(handle->model);
    const csmVector4* screen_colors =
        csmGetDrawableScreenColors(handle->model);

    if (!vertex_counts || !positions || !dynamic_flags || !opacities ||
        !multiply_colors || !screen_colors) {
        return -1;
    }

    const int vertex_count = vertex_counts[drawable_index];
    if (vertex_count < 0 || vertex_count > position_float_capacity / 2) {
        return -1;
    }
    if (vertex_count > 0 && !positions[drawable_index]) return -1;

    for (int vertex = 0; vertex < vertex_count; ++vertex) {
        positions_output[vertex * 2] = positions[drawable_index][vertex].X;
        positions_output[vertex * 2 + 1] = positions[drawable_index][vertex].Y;
    }

    *dynamic_flags_output = static_cast<int>(dynamic_flags[drawable_index]);
    *opacity_output = opacities[drawable_index];

    const csmVector4& multiply = multiply_colors[drawable_index];
    multiply_color_output[0] = multiply.X;
    multiply_color_output[1] = multiply.Y;
    multiply_color_output[2] = multiply.Z;
    multiply_color_output[3] = multiply.W;

    const csmVector4& screen = screen_colors[drawable_index];
    screen_color_output[0] = screen.X;
    screen_color_output[1] = screen.Y;
    screen_color_output[2] = screen.Z;
    screen_color_output[3] = screen.W;

    return vertex_count * 2;
}

}
