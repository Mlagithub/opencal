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
    Plasma,
    Turbo,
    Neon,
    Thermodynamic,
    Bioluminescent,
    ForestGlow,
    Aurora,
    MagmaGlow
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
        } else if (type == ColorPaletteType::Turbo) {
            name = "Turbo";
        } else if (type == ColorPaletteType::Neon) {
            name = "Neon";
        } else if (type == ColorPaletteType::Thermodynamic) {
            name = "Thermodynamic";
        } else if (type == ColorPaletteType::Bioluminescent) {
            name = "Bioluminescent";
        } else if (type == ColorPaletteType::ForestGlow) {
            name = "Forest Glow";
        } else if (type == ColorPaletteType::Aurora) {
            name = "Aurora";
        } else if (type == ColorPaletteType::MagmaGlow) {
            name = "Magma Glow";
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
        case ColorPaletteType::Grayscale:      base = mapGrayscale(v_clamp); break;
        case ColorPaletteType::Viridis:        base = mapViridis(v_clamp); break;
        case ColorPaletteType::Jet:            base = mapJet(v_clamp); break;
        case ColorPaletteType::Plasma:         base = mapPlasma(v_clamp); break;
        case ColorPaletteType::Turbo:          base = mapTurbo(v_clamp); break;
        case ColorPaletteType::Neon:           base = mapNeon(v_clamp); break;
        case ColorPaletteType::Thermodynamic:  return mapThermodynamic(value); // Do not clamp for Thermodynamic
        case ColorPaletteType::Bioluminescent: base = mapBioluminescent(v_clamp); break;
        case ColorPaletteType::ForestGlow:     base = mapForestGlow(v_clamp); break;
        case ColorPaletteType::Aurora:         base = mapAurora(v_clamp); break;
        case ColorPaletteType::MagmaGlow:      base = mapMagmaGlow(v_clamp); break;
        default:                               base = mapGrayscale(v_clamp); break;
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
        uint8_t c = static_cast<uint8_t>((1.0f - v) * 255.0f);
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

    // Turbo approx
    RGBA mapTurbo(float v) const {
        const float c0[3] = {0.1140870231590483f, 0.06288340659796062f, 0.2248337216805064f};
        const float c1[3] = {6.716419385558451f, 3.090835824967396f, 6.273130635234551f};
        const float c2[3] = {-32.09119101689308f, -4.502018898167389f, -14.49257613583271f};
        const float c3[3] = {84.28114006277028f, -4.95460599583161f, 15.65430811219758f};
        const float c4[3] = {-114.921609139268f, 27.67484393630656f, -14.99616056637389f};
        const float c5[3] = {77.29367468132049f, -32.84687595350325f, 10.46820542385153f};
        const float c6[3] = {-20.47043831862529f, 12.38546194787968f, -2.871060935545244f};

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

    // Neon mapping (Light Background)
    RGBA mapNeon(float v) const {
        float r = 0, g = 0, b = 0;
        if (v < 0.333f) {
            float t = v * 3.0f;
            r = 1.0f - t; g = 1.0f; b = 1.0f; // White to Cyan
        } else if (v < 0.666f) {
            float t = (v - 0.333f) * 3.0f;
            r = t; g = 1.0f - t; b = 1.0f; // Cyan to Magenta
        } else {
            float t = (v - 0.666f) * 3.0f;
            r = 1.0f; g = t; b = 1.0f - t; // Magenta to Yellow
        }
        return {
            static_cast<uint8_t>(r * 255.0f),
            static_cast<uint8_t>(g * 255.0f),
            static_cast<uint8_t>(b * 255.0f),
            255
        };
    }

    // Thermodynamic mapping: Negative = Green, 0 = White, Positive = Red
    RGBA mapThermodynamic(float v) const {
        if (v < 0.0f) {
            float t = std::max(0.0f, v + 1.0f); // -1..0 -> 0..1
            return {
                static_cast<uint8_t>(t * 255.0f),
                255,
                static_cast<uint8_t>(t * 255.0f),
                255
            };
        } else {
            float t = std::min(1.0f, v); // 0..1
            return {
                255,
                static_cast<uint8_t>((1.0f - t) * 255.0f),
                static_cast<uint8_t>((1.0f - t) * 255.0f),
                255
            };
        }
    }

private:
    RGBA lerp(RGBA c1, RGBA c2, float t) const {
        return {
            static_cast<uint8_t>(c1.r + t * (c2.r - c1.r)),
            static_cast<uint8_t>(c1.g + t * (c2.g - c1.g)),
            static_cast<uint8_t>(c1.b + t * (c2.b - c1.b)),
            static_cast<uint8_t>(c1.a + t * (c2.a - c1.a))
        };
    }

    struct ColorStop {
        float pos;
        RGBA color;
    };

    RGBA mapGradient(float v, const std::vector<ColorStop>& stops) const {
        if (stops.empty()) return {0, 0, 0, 255};
        if (v <= stops.front().pos) return stops.front().color;
        if (v >= stops.back().pos) return stops.back().color;
        for (size_t i = 0; i < stops.size() - 1; ++i) {
            if (v >= stops[i].pos && v <= stops[i+1].pos) {
                float t = (v - stops[i].pos) / (stops[i+1].pos - stops[i].pos);
                return lerp(stops[i].color, stops[i+1].color, t);
            }
        }
        return stops.back().color;
    }

    RGBA mapBioluminescent(float v) const {
        return mapGradient(v, {
            {0.0f, {10, 10, 25, 255}},
            {0.2f, {48, 25, 82, 255}},
            {0.4f, {115, 29, 122, 255}},
            {0.65f, {230, 30, 130, 255}},
            {0.85f, {255, 180, 50, 255}},
            {1.0f, {255, 255, 230, 255}}
        });
    }

    RGBA mapForestGlow(float v) const {
        return mapGradient(v, {
            {0.0f, {10, 15, 12, 255}},
            {0.25f, {10, 50, 40, 255}},
            {0.5f, {15, 120, 70, 255}},
            {0.75f, {50, 220, 100, 255}},
            {0.9f, {200, 255, 100, 255}},
            {1.0f, {245, 255, 230, 255}}
        });
    }

    RGBA mapAurora(float v) const {
        return mapGradient(v, {
            {0.0f, {15, 10, 20, 255}},
            {0.25f, {15, 30, 85, 255}},
            {0.5f, {0, 140, 160, 255}},
            {0.75f, {0, 230, 110, 255}},
            {0.9f, {180, 255, 80, 255}},
            {1.0f, {240, 255, 220, 255}}
        });
    }

    RGBA mapMagmaGlow(float v) const {
        return mapGradient(v, {
            {0.0f, {12, 8, 10, 255}},
            {0.3f, {90, 15, 20, 255}},
            {0.55f, {180, 30, 20, 255}},
            {0.75f, {240, 100, 10, 255}},
            {0.9f, {255, 210, 30, 255}},
            {1.0f, {255, 255, 200, 255}}
        });
    }
};

} // namespace OpenCAL_Studio

#endif // OPENCAL_STUDIO_COLOR_PALETTE_HPP
