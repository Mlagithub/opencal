#ifndef OPENCAL_STUDIO_COLOR_PALETTE_HPP
#define OPENCAL_STUDIO_COLOR_PALETTE_HPP

#include <vector>
#include <string>
#include <cstdint>
#include <algorithm>
#include <cmath>

namespace OpenCAL_Studio {

enum class ColorPaletteType {
    Grayscale,
    Viridis,
    Jet,
    Plasma
};

struct RGBA {
    uint8_t r, g, b, a;
};

class ColorPalette {
public:
    ColorPalette(ColorPaletteType type = ColorPaletteType::Grayscale) {
        setPalette(type);
    }

    void setPalette(ColorPaletteType type) {
        current_type = type;
        if (type == ColorPaletteType::Grayscale) {
            name = "Grayscale";
        } else if (type == ColorPaletteType::Viridis) {
            name = "Viridis";
        } else if (type == ColorPaletteType::Jet) {
            name = "Jet";
        } else if (type == ColorPaletteType::Plasma) {
            name = "Plasma";
        }
    }

    ColorPaletteType getType() const { return current_type; }
    const std::string& getName() const { return name; }

    // Map a normalized value [0.0, 1.0] to RGBA. Values > 1.0 blend to white.
    RGBA map(float value) const {
        if (value < -0.5f) {
            return {0, 0, 0, 255}; // Special value for particles overlay
        }

        float v_clamp = std::max(0.0f, std::min(1.0f, value));
        RGBA base;
        
        switch (current_type) {
            case ColorPaletteType::Grayscale: base = mapGrayscale(v_clamp); break;
            case ColorPaletteType::Viridis:   base = mapViridis(v_clamp); break;
            case ColorPaletteType::Jet:       base = mapJet(v_clamp); break;
            case ColorPaletteType::Plasma:    base = mapPlasma(v_clamp); break;
            default:                          base = mapGrayscale(v_clamp); break;
        }

        if (value > 1.0f) {
            float blend = std::max(0.0f, std::min(1.0f, value - 1.0f));
            return {
                static_cast<uint8_t>(base.r + (255 - base.r) * blend),
                static_cast<uint8_t>(base.g + (255 - base.g) * blend),
                static_cast<uint8_t>(base.b + (255 - base.b) * blend),
                255
            };
        }
        return base;
    }

private:
    ColorPaletteType current_type;
    std::string name;

    RGBA mapGrayscale(float v) const {
        uint8_t c = static_cast<uint8_t>(v * 255.0f);
        return {c, c, c, 255};
    }

    RGBA mapJet(float v) const {
        float r = std::max(0.0f, std::min(1.0f, 1.5f - std::abs(4.0f * v - 3.0f)));
        float g = std::max(0.0f, std::min(1.0f, 1.5f - std::abs(4.0f * v - 2.0f)));
        float b = std::max(0.0f, std::min(1.0f, 1.5f - std::abs(4.0f * v - 1.0f)));
        return {
            static_cast<uint8_t>(r * 255.0f),
            static_cast<uint8_t>(g * 255.0f),
            static_cast<uint8_t>(b * 255.0f),
            255
        };
    }

    // Viridis approx
    RGBA mapViridis(float v) const {
        const float c0[3] = {0.2777273272234177f, 0.005407344544966578f, 0.3340998053353061f};
        const float c1[3] = {0.1050930431085774f, 1.404613529898575f, 1.384590162594685f};
        const float c2[3] = {-0.3308618287255563f, 0.214847559468213f, 0.09509516302823659f};
        const float c3[3] = {-4.634230498983486f, -5.799100973351585f, -19.33244095627987f};
        const float c4[3] = {6.228269936347081f, 14.17993336680509f, 56.69055260068105f};
        const float c5[3] = {4.776384997670288f, -13.74514537774601f, -65.35303263337234f};
        const float c6[3] = {-5.435455855934631f, 4.645852612178535f, 26.3124352495832f};

        float r = c0[0] + v * (c1[0] + v * (c2[0] + v * (c3[0] + v * (c4[0] + v * (c5[0] + v * c6[0])))));
        float g = c0[1] + v * (c1[1] + v * (c2[1] + v * (c3[1] + v * (c4[1] + v * (c5[1] + v * c6[1])))));
        float b = c0[2] + v * (c1[2] + v * (c2[2] + v * (c3[2] + v * (c4[2] + v * (c5[2] + v * c6[2])))));
        
        return {
            static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, r)) * 255.0f),
            static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, g)) * 255.0f),
            static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, b)) * 255.0f),
            255
        };
    }

    // Plasma approx
    RGBA mapPlasma(float v) const {
        const float c0[3] = {0.05873234392399702f, 0.02333670892565664f, 0.5433401826748754f};
        const float c1[3] = {2.176514634195958f, 0.2383834171260182f, 0.7539604599784036f};
        const float c2[3] = {-2.689460476458034f, -7.455851135738909f, 3.110799939717086f};
        const float c3[3] = {6.130348345893603f, 42.3461881477227f, -28.51885465332158f};
        const float c4[3] = {-11.10743619062271f, -82.66631109428045f, 60.13984767418263f};
        const float c5[3] = {10.02306557647065f, 71.41361770095349f, -54.07218655560067f};
        const float c6[3] = {-3.658713842777788f, -22.93153465461149f, 18.19190778539828f};

        float r = c0[0] + v * (c1[0] + v * (c2[0] + v * (c3[0] + v * (c4[0] + v * (c5[0] + v * c6[0])))));
        float g = c0[1] + v * (c1[1] + v * (c2[1] + v * (c3[1] + v * (c4[1] + v * (c5[1] + v * c6[1])))));
        float b = c0[2] + v * (c1[2] + v * (c2[2] + v * (c3[2] + v * (c4[2] + v * (c5[2] + v * c6[2])))));

        return {
            static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, r)) * 255.0f),
            static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, g)) * 255.0f),
            static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, b)) * 255.0f),
            255
        };
    }
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_COLOR_PALETTE_HPP
