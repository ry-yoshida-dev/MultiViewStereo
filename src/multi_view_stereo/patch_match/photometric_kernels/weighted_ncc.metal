// One thread per (source, hypothesis): the weighted NCC cost of the
// hypothesis' patch in the source, as MetalPhotometricKernel documents.
#include <metal_stdlib>
using namespace metal;

kernel void weighted_ncc(
    device const float* sources [[buffer(0)]],    // (S, 2, Hs, Ws)
    device const float* transfers [[buffer(1)]],  // (S, 3, 3)
    device const float* epipoles [[buffer(2)]],   // (S, 3)
    device const float* pixels [[buffer(3)]],     // (N, 3)
    device const float* planes [[buffer(4)]],     // (N, 3)
    constant float* offsets [[buffer(5)]],        // (K, 2), (row, column)
    device const float* reference [[buffer(6)]],  // (N, K)
    device const float* weights [[buffer(7)]],    // (N, K)
    device float* costs [[buffer(8)]],            // (S, N)
    constant long& source_count [[buffer(9)]],
    constant long& pixel_count [[buffer(10)]],
    constant long& sample_count [[buffer(11)]],
    constant long& height [[buffer(12)]],
    constant long& width [[buffer(13)]],
    constant float& minimum_variance [[buffer(14)]],
    uint index [[thread_position_in_grid]])
{
    // 32-bit index arithmetic, cheaper on Apple GPUs; the counts fit.
    const uint pixels_per_source = (uint)pixel_count;
    if (index >= (uint)source_count * pixels_per_source) {
        return;
    }
    const uint source = index / pixels_per_source;
    const uint pixel = index - source * pixels_per_source;
    const int samples = (int)sample_count;
    const int rows = (int)height;
    const int columns = (int)width;
    const float3 p = float3(pixels[3 * pixel], pixels[3 * pixel + 1], pixels[3 * pixel + 2]);
    const float3 q = float3(planes[3 * pixel], planes[3 * pixel + 1], planes[3 * pixel + 2]);
    device const float* m = transfers + 9 * source;
    const float3 e = float3(epipoles[3 * source], epipoles[3 * source + 1], epipoles[3 * source + 2]);
    // M p - e (q . p) and its derivatives along columns and rows.
    const float qp = dot(q, p);
    const float3 center = float3(
        m[0] * p.x + m[1] * p.y + m[2] * p.z,
        m[3] * p.x + m[4] * p.y + m[5] * p.z,
        m[6] * p.x + m[7] * p.y + m[8] * p.z) - e * qp;
    const float3 along_columns = float3(m[0], m[3], m[6]) - e * q.x;
    const float3 along_rows = float3(m[1], m[4], m[7]) - e * q.y;
    const uint plane_size = (uint)rows * (uint)columns;
    device const float* weighted_image = sources + 2 * (ulong)source * plane_size;
    device const float* validity_image = weighted_image + plane_size;
    device const float* patch_reference = reference + (ulong)pixel * samples;
    device const float* patch_weights = weights + (ulong)pixel * samples;
    // Moments about shifts, the first reference sample and the first valid source
    // sample, which keep the variances clear of cancellation in floats.
    const float reference_shift = patch_reference[0];
    float source_shift = 0.0f;
    bool has_shift = false;
    float total = 0.0f;
    float sum_reference = 0.0f;
    float sum_reference_squares = 0.0f;
    float sum_source = 0.0f;
    float sum_source_squares = 0.0f;
    float sum_products = 0.0f;
    for (int k = 0; k < samples; ++k) {
        const float3 mapped = center + offsets[2 * k + 1] * along_columns + offsets[2 * k] * along_rows;
        if (mapped.z <= 1e-9f) {
            continue;
        }
        const float x = mapped.x / mapped.z;
        const float y = mapped.y / mapped.z;
        if (!(x > -1.0f && y > -1.0f && x < (float)columns && y < (float)rows)) {
            continue;
        }
        const float x_floor = floor(x);
        const float y_floor = floor(y);
        const int x0 = (int)x_floor;
        const int y0 = (int)y_floor;
        const float fx = x - x_floor;
        const float fy = y - y_floor;
        float weighted = 0.0f;
        float validity = 0.0f;
        for (int j = 0; j < 2; ++j) {
            const int row = y0 + j;
            if (row < 0 || row >= rows) {
                continue;
            }
            const float wy = j == 0 ? 1.0f - fy : fy;
            for (int i = 0; i < 2; ++i) {
                const int column = x0 + i;
                if (column < 0 || column >= columns) {
                    continue;
                }
                const float w = wy * (i == 0 ? 1.0f - fx : fx);
                const uint offset = (uint)row * (uint)columns + (uint)column;
                weighted += w * weighted_image[offset];
                validity += w * validity_image[offset];
            }
        }
        if (validity <= 0.0f) {
            continue;
        }
        const float value = weighted / validity;
        if (!has_shift) {
            source_shift = value;
            has_shift = true;
        }
        const float w = patch_weights[k];
        const float r = patch_reference[k] - reference_shift;
        const float v = value - source_shift;
        total += w * validity;
        sum_reference += w * validity * r;
        sum_reference_squares += w * validity * r * r;
        sum_source += w * validity * v;
        sum_source_squares += w * validity * v * v;
        sum_products += w * validity * v * r;
    }
    const float safe_total = max(total, 1e-12f);
    const float mean_reference = sum_reference / safe_total;
    const float mean_source = sum_source / safe_total;
    const float variance_reference = sum_reference_squares / safe_total - mean_reference * mean_reference;
    const float variance_source = sum_source_squares / safe_total - mean_source * mean_source;
    const float covariance = sum_products / safe_total - mean_reference * mean_source;
    float cost = 2.0f;
    if (total >= 0.5f && variance_reference > minimum_variance && variance_source > minimum_variance) {
        const float correlation = covariance / sqrt(max(variance_reference * variance_source, 1e-20f));
        cost = clamp(1.0f - correlation, 0.0f, 2.0f);
    }
    costs[index] = cost;
}
